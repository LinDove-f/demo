from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import uvicorn


# 1. 重新定义模型结构 (必须和之前训练的一模一样)
class EmotionLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=2, num_classes=3):
        super(EmotionLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


# 1. 实例化一个结构完全相同的空白模型
model = EmotionLSTM()

# 2. 加载我们刚刚训练好的“真脑子”权重
try:
    model.load_state_dict(torch.load("brain_weights.pth", map_location=torch.device('cpu')))
    print("✅ 成功加载训练好的模型权重 'brain_weights.pth'！")
except FileNotFoundError:
    print("❌ 警告：找不到权重文件！服务器将使用未训练的随机模型进行盲猜。")

# 3. 设置为推理模式 (关闭 Dropout 等训练专属功能)
model.eval()


# 2. 定义 API 接收的数据格式
class SensorData(BaseModel):
    # 接收一个包含 30 个浮点数的列表，代表 3 秒内的 30 次捏压数据
    time_series: list[float]


# 3. 初始化 FastAPI 应用
app = FastAPI(title="心隅花园 - AI 情绪识别 API")

emotion_labels = ["平静/放松", "焦虑/烦躁", "压抑/宣泄"]


# 4. 编写预测接口
@app.post("/predict")
async def predict_emotion(data: SensorData):
    # 校验数据长度
    if len(data.time_series) != 30:
        return {"error": "需要正好 30 个时间步的数据 (3秒)"}

    # 将接收到的普通列表转换为 PyTorch 需要的张量格式 [batch_size, time_steps, features]
    input_tensor = torch.tensor(data.time_series, dtype=torch.float32).view(1, 30, 1)

    # 进行 AI 推理
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted_idx = torch.max(output.data, 1)

    result_idx = predicted_idx.item()

    # 返回 JSON 结果给微信小程序
    return {
        "status": "success",
        "emotion_code": result_idx,
        "emotion_name": emotion_labels[result_idx]
    }


# 启动服务器
if __name__ == "__main__":
    print("🚀 正在启动心隅花园 AI 大脑 API 服务...")
    uvicorn.run(app, host="0.0.0.0", port=8000)