# APEX wgrad extension

来源：[NVIDIA/apex 575968bc](https://github.com/NVIDIA/apex/tree/575968bc1f9127ccd61003a681472a83af4ff1a1)。
四个C++/CUDA/header文件逐字保留上游源码，许可见LICENSE。编译参数来自该版本setup.py的
`fused_weight_gradient_mlp_cuda`扩展定义，目标为本题H20的SM90。

旧SkyRL镜像没有APEX；直接开启recipe的gradient_accumulation_fusion会在模型初始化失败。
build.py用镜像内CUDA12.8和SkyRL venv Torch2.11编译，并将单个.so安装进同一venv，
让所有Ray worker使用相同ABI。不会关闭融合开关，也不替换为不同梯度算法。
编译发生于服务启动前，不进入RL计时；原始源码随OCI交付，编译缓存不交付。
