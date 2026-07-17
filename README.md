# 指纹身份验证系统

## 运行项目

建议使用 Python 3.10，在项目目录执行：

```powershell
python -m pip install -r requirements.txt
python main.py
```

启动后可使用“特征分析”“指纹登记”“身份验证”和“记录管理”。登记同一人员的同一手指时，需要选择两张指纹图像；本地数据保存在 `data/fingerprints.db`。
