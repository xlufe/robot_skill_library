# 第一批算法来源

batch1_sources.yaml 把两项解析与七项计算对应到旧库、本地实现、阅读过的上游材料和测试。旧库函数按 roboskills/ 相对路径索引，旧库源码 SHA-256 见 [old.json](../integration_batches/batch1/old.json)。本批使用公式、接口及算法思路，没有复制上游源码。

相机公式核对了 [GraspNet API 固定版本](https://github.com/graspnet/graspnetAPI/blob/eb57dd2092d8dbe05312a29c3d0c22f3226efbfc/graspnetAPI/utils/utils.py) 的投影和反投影函数。其毫米深度与特定设备内参不沿用。MJCF 角度默认值和欧拉顺序另核对了 [MuJoCo XML 参考](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler)。

仅旧代码或映射表提及的算法类比保留为 unverified，不能作为直接继承证据。unknown 表示未确认。算法来源和运行时 SkillResult.provenance 分开记录。
