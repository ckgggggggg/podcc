from cgi import parse_multipart
import os
import weakref

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging
import time
import warnings
from collections import OrderedDict, Counter
import copy 
import random
import numpy as np
import cv2

import torch
from torch import autograd
import torch.utils.data as torchdata
from torch.cuda.amp import GradScaler, autocast

# 抑制 torchvision antialias 警告
warnings.filterwarnings("ignore", message=".*antialias.*", category=UserWarning)

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.layers.batch_norm import FrozenBatchNorm2d
from detectron2.engine import DefaultPredictor, DefaultTrainer, default_setup, launch
from detectron2.engine import default_argument_parser, hooks, HookBase
from detectron2.engine.defaults import create_ddp_model
from detectron2.engine.train_loop import AMPTrainer, SimpleTrainer, TrainerBase
from detectron2.solver.build import get_default_optimizer_params, maybe_add_gradient_clipping, build_lr_scheduler
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import build_detection_train_loader, build_detection_test_loader, get_detection_dataset_dicts
from detectron2.data.common import  DatasetFromList, MapDataset
from detectron2.data.samplers import InferenceSampler
from detectron2.utils.events import  get_event_storage
from detectron2.utils import comm
from detectron2.evaluation import COCOEvaluator, verify_results, inference_on_dataset, print_csv_format

from detectron2.solver import LRMultiplier
from detectron2.modeling import build_model
from detectron2.structures import ImageList, Instances, pairwise_iou, Boxes

from fvcore.common.param_scheduler import ParamScheduler
from fvcore.common.checkpoint import Checkpointer

from data.datasets import builtin

from detectron2.evaluation import  PascalVOCDetectionEvaluator, COCOEvaluator, inference_on_dataset

from detectron2.data import build_detection_train_loader, MetadataCatalog
import torch.utils.data as data
from detectron2.data.dataset_mapper import DatasetMapper
import detectron2.data.detection_utils as utils
import detectron2.data.transforms as detT

import torchvision.transforms as T
import torchvision.transforms.functional as tF

from modeling import add_stn_config
from modeling import CustomPascalVOCDetectionEvaluator
import ipdb

logger = logging.getLogger("detectron2")
#C4 路线（无 FPN）。res4 → RPN → proposals → ROIHeads (res5+attn) → CLIP 分类 + bbox 回归
def setup(args):#读取配置
    cfg = get_cfg()
    add_stn_config(cfg)
    #hack to add base yaml 
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_file(model_zoo.get_config_file(cfg.BASE_YAML))
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    default_setup(cfg, args)
    return cfg
#数据预处理

class CustomDatasetMapper(DatasetMapper):
    def __init__(self,cfg,is_train) -> None:
        super().__init__(cfg,is_train)
        self.with_crops = cfg.INPUT.CLIP_WITH_IMG
        self.with_random_clip_crops = cfg.INPUT.CLIP_RANDOM_CROPS
        self.with_jitter = cfg.INPUT.IMAGE_JITTER
        self.cropfn = T.RandomCrop#T.RandomCrop([224,224])
        self.aug = T.ColorJitter(brightness=.5, hue=.3)
        self.crop_size = cfg.INPUT.RANDOM_CROP_SIZE
        virtual_weather_cfg = cfg.INPUT.VIRTUAL_WEATHER
        self.virtual_weather_enabled = bool(is_train and getattr(virtual_weather_cfg, "ENABLED", False))
        self.virtual_weather_types = ("clear", "fog", "night", "rain")
        self.virtual_weather_probs = self._normalize_weather_probs(
            [
                getattr(virtual_weather_cfg, "CLEAR_PROB", 0.3),
                getattr(virtual_weather_cfg, "FOG_PROB", 0.25),
                getattr(virtual_weather_cfg, "NIGHT_PROB", 0.2),
                getattr(virtual_weather_cfg, "RAIN_PROB", 0.25),
            ]
        )
        self.virtual_weather_strength_ranges = {
            "clear": (0.0, 0.0),
            "fog": tuple(float(x) for x in getattr(virtual_weather_cfg, "FOG_STRENGTH_RANGE", [0.2, 0.55])),
            "night": tuple(float(x) for x in getattr(virtual_weather_cfg, "NIGHT_STRENGTH_RANGE", [0.35, 0.75])),
            "rain": tuple(float(x) for x in getattr(virtual_weather_cfg, "RAIN_STRENGTH_RANGE", [0.2, 0.65])),
        }

    @staticmethod
    def _normalize_weather_probs(probs):
        probs = [max(float(p), 0.0) for p in probs]
        total = sum(probs)
        if total <= 0:
            return [1.0, 0.0, 0.0, 0.0]
        return [p / total for p in probs]

    @staticmethod
    def _to_uint8(image):
        return np.clip(image, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _desaturate(image, amount):
        amount = float(np.clip(amount, 0.0, 1.0))
        gray = (
            0.114 * image[..., 0]
            + 0.587 * image[..., 1]
            + 0.299 * image[..., 2]
        )[..., None]
        return image * (1.0 - amount) + gray * amount

    @staticmethod
    def _sample_np_rng():
        return np.random.default_rng(random.randrange(1 << 32))

    def _sample_virtual_weather(self):
        if not self.virtual_weather_enabled:
            return "clear", 0.0

        weather_type = random.choices(self.virtual_weather_types, weights=self.virtual_weather_probs, k=1)[0]
        low, high = self.virtual_weather_strength_ranges[weather_type]
        if weather_type == "clear":
            return weather_type, 0.0
        if high < low:
            low, high = high, low
        return weather_type, random.uniform(low, high)

    def _apply_fog(self, image, severity):
        image = image.astype(np.float32) / 255.0
        transmission = max(0.18, 1.0 - 0.72 * severity)
        airlight = np.full((1, 1, 3), random.uniform(0.78, 0.98), dtype=np.float32)
        fogged = image * transmission + airlight * (1.0 - transmission)
        fogged = self._desaturate(fogged, 0.18 + 0.32 * severity)
        blur_sigma = 0.2 + 1.6 * severity
        if blur_sigma > 0.25:
            fogged = cv2.GaussianBlur(fogged, (0, 0), blur_sigma)
        return self._to_uint8(fogged * 255.0)

    def _apply_night(self, image, severity):
        image = image.astype(np.float32) / 255.0
        gamma = 1.0 + 2.4 * severity
        darkened = np.power(np.clip(image, 0.0, 1.0), gamma)
        darkened *= max(0.2, 1.0 - 0.58 * severity)
        darkened = self._desaturate(darkened, 0.15 + 0.45 * severity)
        tint = np.array([1.0 + 0.10 * severity, 0.98, 0.92 - 0.10 * severity], dtype=np.float32).reshape(1, 1, 3)
        darkened = np.clip(darkened * tint, 0.0, 1.0)
        noise_std = 0.01 + 0.035 * severity
        noise = self._sample_np_rng().normal(0.0, noise_std, size=darkened.shape).astype(np.float32)
        darkened = np.clip(darkened + noise, 0.0, 1.0)
        return self._to_uint8(darkened * 255.0)

    def _apply_rain(self, image, severity):
        image = image.astype(np.float32) / 255.0
        height, width = image.shape[:2]
        rain_mask = np.zeros((height, width), dtype=np.float32)
        density = max(40, int((height * width / 3000.0) * (0.55 + 1.8 * severity)))
        streak_length = max(12, int(min(height, width) * (0.025 + 0.08 * severity)))
        streak_slant = max(3, int(4 + 16 * severity))
        thickness = 1 if severity < 0.55 else 2

        for _ in range(density):
            x0 = random.randint(0, max(width - 1, 0))
            y0 = random.randint(0, max(height - 1, 0))
            x1 = min(width - 1, x0 + streak_slant)
            y1 = min(height - 1, y0 + streak_length)
            cv2.line(rain_mask, (x0, y0), (x1, y1), color=random.uniform(0.5, 1.0), thickness=thickness)

        rain_mask = cv2.GaussianBlur(rain_mask, (0, 0), 0.6 + 1.1 * severity)
        rain_mask = np.clip(rain_mask, 0.0, 1.0)[..., None]

        base = self._desaturate(image, 0.08 + 0.18 * severity)
        base = base * (1.0 - 0.10 * severity) + 0.06 * severity
        rainy = np.clip(base + rain_mask * (0.22 + 0.45 * severity), 0.0, 1.0)
        rainy = cv2.GaussianBlur(rainy, (0, 0), 0.25 + 0.75 * severity)
        return self._to_uint8(rainy * 255.0)

    def _apply_virtual_weather(self, image):
        weather_type, severity = self._sample_virtual_weather()
        if weather_type == "fog":
            return self._apply_fog(image, severity)
        if weather_type == "night":
            return self._apply_night(image, severity)
        if weather_type == "rain":
            return self._apply_rain(image, severity)
        return image

    def __call__(self,dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        # USER: Write your own image loading if it's not from a file
        image = utils.read_image(dataset_dict["file_name"], format=self.image_format)
        utils.check_image_size(dataset_dict, image)
        
        # USER: Remove if you don't do semantic/panoptic segmentation.
        if "sem_seg_file_name" in dataset_dict:
            sem_seg_gt = utils.read_image(dataset_dict.pop("sem_seg_file_name"), "L").squeeze(2)
        else:
            sem_seg_gt = None

        aug_input = detT.AugInput(image, sem_seg=sem_seg_gt)
        transforms = self.augmentations(aug_input)
        image, sem_seg_gt = aug_input.image, aug_input.sem_seg
        image = self._apply_virtual_weather(image)

        image_shape = image.shape[:2]  # h, w
        # Pytorch's dataloader is efficient on torch.Tensor due to shared-memory,
        # but not efficient on large generic data structures due to the use of pickle & mp.Queue.
        # Therefore it's important to use torch.Tensor.
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        if sem_seg_gt is not None:
            dataset_dict["sem_seg"] = torch.as_tensor(sem_seg_gt.astype("long"))

        # USER: Remove if you don't use pre-computed proposals.
        # Most users would not need this feature.
        if self.proposal_topk is not None:
            utils.transform_proposals(
                dataset_dict, image_shape, transforms, proposal_topk=self.proposal_topk
            )
       
        if not self.is_train:
            # USER: Modify this if you want to keep them for some reason.
            dataset_dict.pop("annotations", None)
            dataset_dict.pop("sem_seg_file_name", None)
            return dataset_dict

        if "annotations" in dataset_dict:
            self._transform_annotations(dataset_dict, transforms, image_shape)

        if self.with_jitter:
            dataset_dict["jitter_image"] = self.aug(dataset_dict["image"])
            
        if self.with_crops:
            bbox = dataset_dict['instances'].gt_boxes.tensor
            csx = (bbox[:,0] + bbox[:,2])*0.5
            csy = (bbox[:,1] + bbox[:,3])*0.5
            maxwh = torch.maximum(bbox[:,2]-bbox[:,0],bbox[:,3]-bbox[:,1])
            crops = list()
            gt_boxes = list()
            mean=[0.48145466, 0.4578275, 0.40821073]
            std=[0.26862954, 0.26130258, 0.27577711]    
            for cx,cy,maxdim,label,box in zip(csx,csy,maxwh,dataset_dict['instances'].gt_classes, bbox):

                if int(maxdim) < 10:
                    continue
                x0 = torch.maximum(cx-maxdim*0.5,torch.tensor(0))
                y0 = torch.maximum(cy-maxdim*0.5,torch.tensor(0))
                try:
                    imcrop = T.functional.resized_crop(
                        dataset_dict['image'],
                        top=int(y0),
                        left=int(x0),
                        height=int(maxdim),
                        width=int(maxdim),
                        size=224,
                        antialias=True
                    )
                    imcrop = imcrop.flip(0)/255 # bgr --> rgb for clip
                    imcrop = T.functional.normalize(imcrop,mean,std)
                    # print(x0,y0,x0+maxdim,y0+maxdim,dataset_dict['image'].shape)
                    # print(imcrop.min(),imcrop.max() )
                    gt_boxes.append(box.reshape(1,-1))
                except Exception as e:
                    print(e)
                    print('crops:',x0,y0,maxdim)
                    exit()
                # crops.append((imcrop,label))
                crops.append(imcrop.unsqueeze(0))
            
            if len(crops) == 0:
                dataset_dict['crops'] = []
            else:
                dataset_dict['crops'] = [torch.cat(crops,0),Boxes(torch.cat(gt_boxes,0))]

        if self.with_random_clip_crops:
            crops = []
            rbboxs = []
            
            for i in range(15):
                p = self.cropfn.get_params(dataset_dict['image'],[self.crop_size,self.crop_size])
                c = tF.crop(dataset_dict['image'],*p)
                if self.crop_size != 224:
                    c = tF.resize(img=c, size=224, antialias=True)
                crops.append(c)
                rbboxs.append(p)
            
            crops = torch.stack(crops)
            dataset_dict['randomcrops'] = crops

            #apply same crop bbox to the jittered image
            if self.with_jitter:
                jitter_crops = []
                for p in rbboxs:
                    jc = tF.crop(dataset_dict['jitter_image'],*p) 
                    if self.crop_size != 224:
                        jc = tF.resize(img=jc, size=224, antialias=True)
                    jitter_crops.append(jc)
           
                jcrops = torch.stack(jitter_crops)
                dataset_dict['jitter_randomcrops'] = jcrops
        return dataset_dict
#未使用
class CombineLoaders(data.IterableDataset):
    def __init__(self,loaders):
        self.loaders = loaders

    def __iter__(self,):
        dd = iter(self.loaders[1])
        for d1 in self.loaders[0]:
            try:
                d2 = next(dd)
            except:
                dd=iter(self.loaders[1])
                d2 = next(dd)

            list_out_dict=[]
            for v1,v2 in zip(d1,d2):
                out_dict = {}
                for k in v1.keys():
                    out_dict[k] = (v1[k],v2[k])
                list_out_dict.append(out_dict)

            yield list_out_dict
#DefaultTrainer 是detectron2里的
class Trainer(DefaultTrainer):

    def __init__(self,cfg) -> None:
        TrainerBase.__init__(self)
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        data_loader = self.build_train_loader(cfg)

        model = create_ddp_model(
            model,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
        self._trainer = (AMPTrainer if cfg.SOLVER.AMP.ENABLED else SimpleTrainer)(
            model, data_loader, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)
        self.checkpointer = DetectionCheckpointer(
            model,
            cfg.OUTPUT_DIR,
            trainer=weakref.proxy(self),
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg
        self.grad_scaler = GradScaler(enabled=cfg.SOLVER.AMP.ENABLED)

        self.register_hooks(self.build_hooks())
        self.teach_model = None
        self.off_opt_interval = np.arange(0,cfg.SOLVER.MAX_ITER,cfg.OFFSET_OPT_INTERVAL[0]).tolist()
        self.off_opt_iters = cfg.OFFSET_OPT_ITERS

    @classmethod
    #实例化 ClipRCNNWithClipBackbone[Trainable]（meta_arch.py）
    #没重写
    def build_model(cls, cfg):
        """
        Returns:
            torch.nn.Module:
        It now calls :func:`detectron2.modeling.build_model`.
        Overwrite it if you'd like a different model.
        """
        model = build_model(cfg)
        

        logger = logging.getLogger(__name__)
        logger.info("Model:\n{}".format(model))

        return model

    @classmethod
    #数据使用CustomDatasetMapper构建训练DataLoader
    def build_train_loader(cls,cfg):
        original  = cfg.DATASETS.TRAIN
        print(original)
        loader_cfg = cfg.clone()
        loader_cfg.defrost()
        loader_cfg.DATASETS.TRAIN = (original[0],)
        loader_cfg.freeze()
        data_loader1 = build_detection_train_loader(loader_cfg, mapper=CustomDatasetMapper(loader_cfg, True))
        return data_loader1

    @classmethod
    #build_evaluator: 按数据集类型选用自定义 PascalVOC 评估或 COCO 评估。
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        if MetadataCatalog.get(dataset_name).evaluator_type == 'pascal_voc':
            return CustomPascalVOCDetectionEvaluator(dataset_name)
        else:
            return COCOEvaluator(dataset_name, output_dir=output_folder)

    @classmethod
    #build_optimizer: 按参数名/requires_grad 分两组：
    # 含 “offset” 的用 Adam(lr=0.01)；
    # 其他用 SGD(BASE_LR 等超参)；返回双优化器，并可加梯度裁剪。
    def build_optimizer(cls,cfg,model):
        
        trainable = {'others':[],'offset':[]}

        for name,val in model.named_parameters():
            head = name.split('.')[0]
            #previously was setting all params to be true
            if val.requires_grad == True:
                print(name)
                if 'offset' in name:
                    trainable['offset'].append(val)   
                else:
                    trainable['others'].append(val)

        optimizer1 = torch.optim.SGD(
            trainable['others'],
            cfg.SOLVER.BASE_LR,
            momentum=cfg.SOLVER.MOMENTUM,
            nesterov=cfg.SOLVER.NESTEROV,
            weight_decay=cfg.SOLVER.WEIGHT_DECAY,
        )

        optimizer2 = torch.optim.Adam(
            trainable['offset'],
            0.01,
        )
        return (maybe_add_gradient_clipping(cfg, optimizer1),maybe_add_gradient_clipping(cfg, optimizer2))

    #前向/损失
    def run_step(self):
        """
        Implement the standard training logic described above.
        """


        assert self.model.training, "[SimpleTrainer] model was changed to eval mode!"
        start = time.perf_counter()
        """
        If you want to do something with the data, you can wrap the dataloader.
        """
        data = next(self._trainer._data_loader_iter)
        data_time = time.perf_counter() - start

        """
        If you want to do something with the losses, you can wrap the model.
        """
        data_s = data

        opt_phase = False
        loss_dict = {}

        
        """
        If you need to accumulate gradients or do something similar, you can
        wrap the optimizer with your custom `zero_grad()` method.
        """
        self.optimizer[0].zero_grad(set_to_none=True)
        self.optimizer[1].zero_grad(set_to_none=True)

        if self.cfg.SOLVER.AMP.ENABLED:
            with autocast():
                loss_dict_s = self.model(data_s)
                loss = 0
                for k, v in loss_dict_s.items():
                    loss += v

            self.grad_scaler.scale(loss).backward()

            if not opt_phase:
                self.grad_scaler.step(self.optimizer[0])
            else:
                self.grad_scaler.step(self.optimizer[1])
            self.grad_scaler.update()
        else:
            loss_dict_s = self.model(data_s)
            loss = 0
            for k, v in loss_dict_s.items():
                loss += v

            loss.backward()

            if not opt_phase:
                self.optimizer[0].step()
            else:
                self.optimizer[1].step()
        
        for k,v in loss_dict_s.items():
            loss_dict.update({k:v})
        
        # 显式添加 total_loss 和各个损失项到 loss_dict
        loss_dict['total_loss'] = loss
        # 显式添加各个损失组件（如果存在则添加，确保这些标准名称被包含）
        loss_components = ['loss_cls', 'loss_box_reg', 'loss_rpn_cls', 'loss_rpn_loc']
        for component in loss_components:
            if component in loss_dict_s:
                loss_dict[component] = loss_dict_s[component]
        
        # print(loss_di ct)
        self._trainer._write_metrics(loss_dict, data_time)
        """
        If you need gradient clipping/scaling or other processing, you can
        wrap the optimizer with your custom `step()` method. But it is
        suboptimal as explained in https://arxiv.org/abs/2006.15704 Sec 3.2.4
        """

    def build_hooks(self):#周期 checkpoint、评估（COCO/自定义 PASCAL）、PreciseBN、日志等
        """
        Build a list of default hooks, including timing, evaluation,
        checkpointing, lr scheduling, precise BN, writing events.
        Returns:
            list[HookBase]:
        """
        cfg = self.cfg.clone()
        cfg.defrost()
        cfg.DATALOADER.NUM_WORKERS = 0  # save some memory and time for PreciseBN

        ret = [
            hooks.IterationTimer(),
            LRScheduler(),
            hooks.PreciseBN(
                # Run at the same freq as (but before) evaluation.
                cfg.TEST.EVAL_PERIOD,
                self.model,
                # Build a new data loader to not affect training
                self.build_train_loader(cfg),
                cfg.TEST.PRECISE_BN.NUM_ITER,
            )
            if cfg.TEST.PRECISE_BN.ENABLED and get_bn_modules(self.model)
            else None,
        ]

        # Do PreciseBN before checkpointer, because it updates the model and need to
        # be saved by checkpointer.
        # This is not always the best: if checkpointing has a different frequency,
        # some checkpoints may have more precise statistics than others.
        if comm.is_main_process():
            ret.append(hooks.PeriodicCheckpointer(self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD))

        def test_and_save_results():
            self._last_eval_results = self.test(self.cfg, self.model)
            return self._last_eval_results

        def do_test_st(flag):
            if flag == 'st':
                model = self.model 
            else:
                print("Error in the flag")

            results = OrderedDict()
            for dataset_name in self.cfg.DATASETS.TEST:
                data_loader = build_detection_test_loader(self.cfg, dataset_name)
                evaluator = CustomPascalVOCDetectionEvaluator(dataset_name)
                results_i = inference_on_dataset(model, data_loader, evaluator)
                results[dataset_name] = results_i
                if comm.is_main_process():
                    logger.info("Evaluation results for {} in csv format:".format(dataset_name))
                    print_csv_format(results_i)
                    storage = get_event_storage()
                    storage.put_scalar(f'{dataset_name}_AP50', results_i['bbox']['AP50'],smoothing_hint=False)
            if len(results) == 1:
                results = list(results.values())[0]
            return results
        
       
        # Do evaluation after checkpointer, because then if it fails,
        # we can use the saved checkpoint to debug.
        ret.append(hooks.EvalHook(cfg.TEST.EVAL_PERIOD, test_and_save_results))
        ret.append(hooks.EvalHook(cfg.TEST.EVAL_SAVE_PERIOD, lambda flag='st': do_test_st(flag)))

        if comm.is_main_process():
            # Here the default print/log frequency of each writer is used.
            # run writers in the end, so that evaluation metrics are written
            ret.append(hooks.PeriodicWriter(self.build_writers(), period=20))
        return ret

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        #对主优化器构建 LR 调度（第二个优化器未调度）。
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """

        return build_lr_scheduler(cfg, optimizer[0])

    def state_dict(self):
        #额外保存/加载两个优化器状态。
        # 临时替换 _trainer.optimizer 为第一个优化器，以便 super().state_dict() 能正常工作
        original_optimizer = self._trainer.optimizer
        self._trainer.optimizer = self.optimizer[0]
        try:
            ret = super().state_dict()
        finally:
            # 恢复原始的 optimizer 元组
            self._trainer.optimizer = original_optimizer
        
        # 移除父类添加的单个 optimizer，替换为两个优化器
        if "_trainer" in ret:
            ret["_trainer"].pop("optimizer", None)
        ret["optimizer1"] = self.optimizer[0].state_dict()
        ret["optimizer2"] = self.optimizer[1].state_dict()
        return ret

    def load_state_dict(self, state_dict):
        logger = logging.getLogger(__name__)
        
        # 判断检查点格式：新格式有 optimizer1/optimizer2，旧格式只有 _trainer["optimizer"]
        has_new_format = "optimizer1" in state_dict or "optimizer2" in state_dict
        has_old_format = "_trainer" in state_dict and "optimizer" in state_dict.get("_trainer", {})
        
        # 临时替换 _trainer.optimizer 为第一个优化器，以便 super().load_state_dict() 能正常工作
        original_optimizer = self._trainer.optimizer
        self._trainer.optimizer = self.optimizer[0]
        try:
            # 创建临时状态字典，确保父类期望的结构存在
            temp_state = state_dict.copy()
            if "_trainer" in temp_state:
                temp_state["_trainer"] = temp_state["_trainer"].copy()
                # 如果父类期望 optimizer 键，需要确保它存在
                if "optimizer" not in temp_state["_trainer"]:
                    if has_new_format and "optimizer1" in state_dict:
                        # 新格式：使用 optimizer1 的状态作为临时 optimizer，供父类加载
                        # 注意：这只是为了让父类不报错，实际加载会在后面单独进行
                        temp_state["_trainer"]["optimizer"] = state_dict["optimizer1"]
                    elif has_old_format:
                        # 旧格式：应该已经有 optimizer 了，这里不应该执行
                        pass
                    else:
                        # 既没有新格式也没有旧格式，创建空状态
                        logger.warning("No optimizer state found in checkpoint. Optimizer state will be reset.")
                        temp_state["_trainer"]["optimizer"] = self.optimizer[0].state_dict()
            else:
                # 如果 _trainer 键不存在，创建一个基本的 _trainer 结构
                temp_state["_trainer"] = {}
                if has_new_format and "optimizer1" in state_dict:
                    temp_state["_trainer"]["optimizer"] = state_dict["optimizer1"]
                elif has_old_format:
                    temp_state["_trainer"] = state_dict.get("_trainer", {}).copy()
                else:
                    logger.warning("No optimizer state found in checkpoint. Optimizer state will be reset.")
                    temp_state["_trainer"]["optimizer"] = self.optimizer[0].state_dict()
            
            # 调用父类加载（这会加载 _trainer 中的 optimizer 到 self.optimizer[0]）
            super().load_state_dict(temp_state)
        finally:
            # 恢复原始的 optimizer 元组
            self._trainer.optimizer = original_optimizer
        
        # 现在单独加载两个优化器的状态
        # 对于新格式：直接加载 optimizer1 和 optimizer2（会覆盖父类刚才加载的）
        # 对于旧格式：父类已经加载了 optimizer 到 optimizer[0]，这里只需要处理 optimizer2
        if has_new_format:
            # 新格式：加载 optimizer1 和 optimizer2
            if "optimizer1" in state_dict:
                self.optimizer[0].load_state_dict(state_dict["optimizer1"])
            else:
                logger.warning("optimizer1 not found in checkpoint, skipping optimizer state loading")
            
            if "optimizer2" in state_dict:
                self.optimizer[1].load_state_dict(state_dict["optimizer2"])
            else:
                logger.warning("optimizer2 not found in checkpoint, skipping optimizer state loading")
        elif has_old_format:
            # 旧格式：父类已经加载了 optimizer 到 optimizer[0]，optimizer2 无法恢复
            logger.info("Loading from old checkpoint format with single optimizer. optimizer2 state will be reset.")
            # optimizer[0] 已经在父类加载时恢复了，不需要再次加载
            # optimizer[1] 无法恢复，会使用初始状态
        else:
            # 没有优化器状态，两个优化器都会使用初始状态
            logger.warning("No optimizer state found in checkpoint. Both optimizers will use initial state.")



class LRScheduler(HookBase):
    """
    A hook which executes a torch builtin LR scheduler and summarizes the LR.
    It is executed after every iteration.
    一个用于执行 PyTorch 内置学习率调度器并汇总当前学习率的 Hook。
    该 Hook 会在每一次迭代结束后被执行。
    """

    def __init__(self, optimizer=None, scheduler=None):
        """
        Args:
            optimizer (torch.optim.Optimizer):
            scheduler (torch.optim.LRScheduler or fvcore.common.param_scheduler.ParamScheduler):
                if a :class:`ParamScheduler` object, it defines the multiplier over the base LR
                in the optimizer.
        If any argument is not given, will try to obtain it from the trainer.
        """
        self._optimizer = optimizer
        self._scheduler = scheduler

    def before_train(self):
        self._optimizer = self._optimizer or self.trainer.optimizer
        if isinstance(self.scheduler, ParamScheduler):
            self._scheduler = LRMultiplier(
                self._optimizer,
                self.scheduler,
                self.trainer.max_iter,
                last_iter=self.trainer.iter - 1,
            )
        self._best_param_group_id1 = LRScheduler.get_best_param_group_id(self._optimizer[0])
        self._best_param_group_id2 = LRScheduler.get_best_param_group_id(self._optimizer[1])


    @staticmethod
    def get_best_param_group_id(optimizer):
        # NOTE: some heuristics on what LR to summarize
        # summarize the param group with most parameters
        largest_group = max(len(g["params"]) for g in optimizer.param_groups)

        if largest_group == 1:
            # If all groups have one parameter,
            # then find the most common initial LR, and use it for summary
            lr_count = Counter([g["lr"] for g in optimizer.param_groups])
            lr = lr_count.most_common()[0][0]
            for i, g in enumerate(optimizer.param_groups):
                if g["lr"] == lr:
                    return i
        else:
            for i, g in enumerate(optimizer.param_groups):
                if len(g["params"]) == largest_group:
                    return i

    def after_step(self):
        lr1 = self._optimizer[0].param_groups[self._best_param_group_id1]["lr"]
        self.trainer.storage.put_scalar("lr1", lr1, smoothing_hint=False)

        lr2 = self._optimizer[1].param_groups[self._best_param_group_id2]["lr"]
        self.trainer.storage.put_scalar("lr2", lr2, smoothing_hint=False)

        self.scheduler.step()

    @property
    def scheduler(self):
        return self._scheduler or self.trainer.scheduler

    def state_dict(self):
        if isinstance(self.scheduler, torch.optim.lr_scheduler._LRScheduler):
            return self.scheduler.state_dict()
        return {}

    def load_state_dict(self, state_dict):
        if isinstance(self.scheduler, torch.optim.lr_scheduler._LRScheduler):
            logger = logging.getLogger(__name__)
            logger.info("Loading scheduler from state_dict ...")
            self.scheduler.load_state_dict(state_dict)
#构建测试 DataLoader 的辅助函数（未在 main 里用）。
def custom_build_detection_test_loader(cfg,dataset_name,mapper=None):

    if isinstance(dataset_name, str):
        dataset_name = [dataset_name]

    dataset = get_detection_dataset_dicts(
        dataset_name,
        filter_empty=False,
        proposal_files=[
            cfg.DATASETS.PROPOSAL_FILES_TEST[list(cfg.DATASETS.TEST).index(x)] for x in dataset_name
        ]
        if cfg.MODEL.LOAD_PROPOSALS
        else None,
    )
    if mapper is None:
        mapper = DatasetMapper(cfg, False)
   
    if isinstance(dataset, list):
        dataset = DatasetFromList(dataset, copy=False)
    if mapper is not None:
        dataset = MapDataset(dataset, mapper)

    sampler = None
    if isinstance(dataset, torchdata.IterableDataset):
        assert sampler is None, "sampler must be None if dataset is IterableDataset"
    else:
        if sampler is None:
            sampler = InferenceSampler(len(dataset))
    collate_fn  = None

    def trivial_batch_collator(batch):
        """
        A batch collator that does nothing.
        """
        return batch

    return torchdata.DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        drop_last=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        collate_fn=trivial_batch_collator if collate_fn is None else collate_fn,
    )

#对 TEST 集运行推理评估，返回指标。
def do_test(cfg, model, model_type=''):
    results = OrderedDict()
    for dataset_name in cfg.DATASETS.TEST:
        data_loader = build_detection_test_loader(cfg, dataset_name)
        evaluator = CustomPascalVOCDetectionEvaluator(dataset_name)
        results_i = inference_on_dataset(model, data_loader, evaluator)
        results[dataset_name] = results_i
        if comm.is_main_process():
            logger.info("Evaluation results for {} in csv format:".format(dataset_name))
            print_csv_format(results_i)

        if len(results) == 1:       
            results = list(results.values())[0]
    return results
def set_seed(seed: int):
    """
    固定随机种子，保证可复现性。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 为了更可复现，关闭 cuDNN 的自动优化
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_distributed_training(cfg, per_gpu_batch_size=3):
    """
    Keep per-GPU batch size fixed and derive total batch size from world size.
    """
    world_size = comm.get_world_size()
    total_batch_size = per_gpu_batch_size * world_size
    cfg.defrost()
    cfg.SOLVER.IMS_PER_BATCH = total_batch_size
    cfg.freeze()
    logger.info(
        "Distributed training config: world_size=%s, per_gpu_batch_size=%s, total_batch_size=%s",
        world_size,
        per_gpu_batch_size,
        total_batch_size,
    )
    return cfg


def main(args):
    cfg = setup(args)
    cfg = configure_distributed_training(cfg, per_gpu_batch_size=3)

    # 使用 Detectron2 配置中的 SEED，如果没有则默认 42
    seed = getattr(cfg, "SEED", 42)
    # 一些配置中会用 -1 表示“不固定种子”，这里统一映射到一个合法的非负种子
    if seed is None or seed < 0:
        print(f"Config SEED={seed}, reset to 42 for reproducibility")
        seed = 42
    rank_seed = seed + comm.get_rank()
    print(f"Using fixed random seed: {rank_seed} (base seed={seed}, rank={comm.get_rank()})")
    set_seed(rank_seed)
    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        return do_test(cfg,model)
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    for dataset_name in cfg.DATASETS.TEST:
        if 'daytime_clear_test' in dataset_name :
            trainer.register_hooks([
                    hooks.BestCheckpointer(cfg.TEST.EVAL_SAVE_PERIOD,trainer.checkpointer,f'{dataset_name}_AP50',file_prefix='daytime_clear_model_best'),
                    ])

    trainer.train()
    

if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
