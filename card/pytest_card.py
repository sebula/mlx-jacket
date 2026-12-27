"""pytest -p pytest_card: MLX's Python tests on the NVIDIA card in the joint build. For them it is a Linux machine's MLX:
mx.gpu is the card."""
import mlx.core as mx

mx.gpu = mx.Device(mx.gpu, 1)
mx.set_default_device(mx.gpu)
