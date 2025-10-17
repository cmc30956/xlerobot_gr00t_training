from gr00t.experiment.data_config import BaseDataConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.video import VideoToTensor, VideoCrop, VideoResize, VideoColorJitter, VideoToNumpy
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.model.transforms import GR00TTransform

class MyDualArmConfig(BaseDataConfig):
    # 1. 完全对齐官方的键配置（与你的 modality.json 匹配）
    video_keys = ["video.left_arm_wrist", "video.right_arm_wrist", "video.head"]
    state_keys = [
        "state.left_arm", "state.left_gripper",
        "state.right_arm", "state.right_gripper",
        "state.head_motors", "state.base_vel"
    ]
    action_keys = [
        "action.left_arm", "action.left_gripper",
        "action.right_arm", "action.right_gripper",
        "action.head_motors", "action.base_vel"
    ]
    language_keys = ["annotation.human.task_description"]
    
    # 2. 对齐官方的帧索引格式（observation_indices 取当前帧，action_indices 取未来16步）
    observation_indices = [0]
    action_indices = list(range(16))  # 关键修正！官方统一用这个格式
    
    def transform(self) -> ComposedModalityTransform:
        # 3. 完全对齐官方的 transform 流程（包含所有强制变换）
        transforms = [
            # ---------------------- 视频预处理（与官方一致）----------------------
            VideoToTensor(apply_to=self.video_keys),  # 视频转Tensor
            VideoCrop(apply_to=self.video_keys, scale=0.95),  # 随机裁剪（数据增强）
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),  # 官方统一224x224
            VideoColorJitter(apply_to=self.video_keys, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),  # 颜色增强
            VideoToNumpy(apply_to=self.video_keys),  # 转为Numpy格式（模型输入要求）
            
            # ---------------------- 状态预处理（官方强制）----------------------
            StateActionToTensor(apply_to=self.state_keys),  # 状态转Tensor
            StateActionTransform(apply_to=self.state_keys, normalization_modes={key: "min_max" for key in self.state_keys}),  # 状态归一化
            
            # ---------------------- 动作预处理（官方强制）----------------------
            StateActionToTensor(apply_to=self.action_keys),  # 动作转Tensor
            StateActionTransform(apply_to=self.action_keys, normalization_modes={key: "min_max" for key in self.action_keys}),  # 动作归一化
            
            # ---------------------- 模态拼接（官方强制，解决键映射问题）----------------------
            ConcatTransform(
                video_concat_order=self.video_keys,  # 按顺序拼接多摄像头视频
                state_concat_order=self.state_keys,  # 拼接多维度状态
                action_concat_order=self.action_keys  # 拼接多维度动作
            ),
            
            # ---------------------- 模型适配（官方强制，关键！）----------------------
            GR00TTransform(
                state_horizon=len(self.observation_indices),  # 状态观测步数（1步）
                action_horizon=len(self.action_indices),      # 动作预测步数（16步，与官方一致）
                max_state_dim=64,  # 官方统一最大状态维度
                max_action_dim=32  # 官方统一最大动作维度
            )
        ]
        return ComposedModalityTransform(transforms=transforms)
