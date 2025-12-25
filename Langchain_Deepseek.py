from langchain_openai import ChatOpenAI
import os

# 设置DeepSeek API密钥
os.environ["DEEPSEEK_API_KEY"] = "sk-7797837b9bdc4c65bf1eed7a64d88fe2"

# 创建DeepSeek Chat模型实例
ll1 = ChatOpenAI(
    model="deepseek-chat",  # DeepSeek模型名称
    openai_api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",  # DeepSeek API端点
    temperature=0.7
)

print(f"type: {type(ll1)}")

# 调用模型
responses = ll1.invoke("什么意思，为什么没有南京")
print(responses.content)