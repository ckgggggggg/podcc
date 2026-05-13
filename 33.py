
from transformers import AutoTokenizer, AutoModel

save_dir = r"C:/Users/长宽高/Desktop/毕业论文/OD/pretrained"

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")

tokenizer.save_pretrained(save_dir)
model.save_pretrained(save_dir)
