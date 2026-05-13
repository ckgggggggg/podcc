"""
检查checkpoint中是否包含mask模块的参数
"""
import torch
import sys
import os

def check_checkpoint_params(checkpoint_path):
    """
    检查checkpoint中是否包含mask相关的参数
    
    Args:
        checkpoint_path: checkpoint文件路径
    """
    if not os.path.exists(checkpoint_path):
        print(f"错误: checkpoint文件不存在: {checkpoint_path}")
        return
    
    print(f"正在加载checkpoint: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    except Exception as e:
        print(f"加载checkpoint失败: {e}")
        return
    
    # 获取模型参数
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    
    print("\n" + "="*80)
    print("检查mask模块参数...")
    print("="*80)
    
    # 要检查的mask模块路径
    mask_paths = [
        'backbone.enc.layer4.0.mask_c1',
        'backbone.enc.layer4.0.mask_c2',
        'backbone.enc.layer4.0.mask_s',
        'backbone.enc.layer4.1.mask_c1',
        'backbone.enc.layer4.1.mask_c2',
        'backbone.enc.layer4.1.mask_s',
        'backbone.enc.layer4.2.mask_c1',
        'backbone.enc.layer4.2.mask_c2',
        'backbone.enc.layer4.2.mask_s',
    ]
    
    # 统计信息
    found_params = []
    missing_params = []
    
    # 检查每个mask模块
    for base_path in mask_paths:
        # 检查常见的mask子模块参数
        sub_modules = [
            f'{base_path}.atten_c_bn.weight',
            f'{base_path}.atten_c_bn.bias',
            f'{base_path}.atten_c_conv.weight',
            f'{base_path}.atten_c_fc1.weight',
            f'{base_path}.slot_attention.to_q.weight',
            f'{base_path}.atten_s.weight',  # 仅对mask_s
        ]
        
        found_in_module = False
        for param_name in sub_modules:
            # 对于mask_s，atten_s.weight存在；对于mask_c，atten_s不存在
            if 'mask_s' in base_path and 'atten_s.weight' in param_name:
                if param_name in state_dict:
                    found_in_module = True
                    found_params.append(param_name)
            elif 'mask_s' not in base_path and 'atten_s.weight' not in param_name:
                if param_name in state_dict:
                    found_in_module = True
                    found_params.append(param_name)
        
        if not found_in_module:
            missing_params.append(base_path)
    
    # 打印结果
    print(f"\n找到的mask参数数量: {len(found_params)}")
    if found_params:
        print("\n前10个找到的参数示例:")
        for param in found_params[:10]:
            print(f"  ✓ {param}")
        if len(found_params) > 10:
            print(f"  ... 还有 {len(found_params) - 10} 个参数")
    
    print(f"\n缺失的mask模块: {len(missing_params)}")
    if missing_params:
        print("\n缺失的模块:")
        for module in missing_params:
            print(f"  ✗ {module}")
    
    # 检查所有layer4的参数
    print("\n" + "="*80)
    print("检查layer4的所有参数...")
    print("="*80)
    
    layer4_params = [k for k in state_dict.keys() if 'layer4' in k]
    mask_params_in_layer4 = [k for k in layer4_params if 'mask' in k]
    
    print(f"\nlayer4总参数数量: {len(layer4_params)}")
    print(f"layer4中mask相关参数数量: {len(mask_params_in_layer4)}")
    
    if mask_params_in_layer4:
        print("\n找到的mask参数:")
        for param in mask_params_in_layer4[:20]:  # 只显示前20个
            print(f"  ✓ {param}")
        if len(mask_params_in_layer4) > 20:
            print(f"  ... 还有 {len(mask_params_in_layer4) - 20} 个参数")
    else:
        print("\n⚠️  checkpoint中没有找到任何mask相关参数！")
        print("   这意味着checkpoint是在mask模块添加之前保存的。")
    
    # 检查layer4的结构
    print("\n" + "="*80)
    print("检查layer4的结构...")
    print("="*80)
    
    # 检查layer4中是否有dynamic相关的参数
    dynamic_indicators = []
    for key in layer4_params:
        if any(indicator in key for indicator in ['mask', 'slot_attention', 'atten_c', 'atten_s']):
            dynamic_indicators.append(key)
    
    if dynamic_indicators:
        print(f"\n✓ 找到 {len(dynamic_indicators)} 个dynamic/mask相关参数")
        print("  说明checkpoint中可能包含mask模块")
    else:
        print("\n✗ 没有找到dynamic/mask相关参数")
        print("  说明checkpoint中的layer4可能是非dynamic版本（没有mask模块）")
    
    # 总结
    print("\n" + "="*80)
    print("总结")
    print("="*80)
    
    if mask_params_in_layer4:
        print("✓ checkpoint中包含mask模块参数")
        print("  当前模型应该能够完全加载这些参数")
    else:
        print("✗ checkpoint中不包含mask模块参数")
        print("  当前模型会创建新的mask模块，并使用随机初始化")
        print("  这是正常的，不会影响训练")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python check_checkpoint_params.py <checkpoint_path>")
        print("示例: python check_checkpoint_params.py all_outs/diverse_weather/daytime_clear_model_best.pth")
    
    
    checkpoint_path = 'all_outs/diverse_weather/daytime_clear_model_best.pth'
    check_checkpoint_params(checkpoint_path)

