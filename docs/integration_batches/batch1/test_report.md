# 第一批实测结果

Python 3.12.0，NumPy 2.2.4。测试工作目录为独立复制的 robot_skill_library。测试进程设置 PYTHONUTF8=1、PYTHONDONTWRITEBYTECODE=1，均在副本运行。旧源码对照另复制 roboskills 到同级 legacy。下方列出实际命令，只有工作目录改为可复用的相对说明。

|阶段|测试集|发现 / 运行|通过|失败|错误|跳过|未执行|退出码|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|修改前|tests.unit|440|440|0|0|0|0|0|
|修改前|tests.integration|405|405|0|0|0|0|0|
|修改前|tests.simulation|0|0|0|0|0|0|5|
|修改前|llm_mcp_experiments|215|215|0|0|0|0|0|
|最终|new_unit|32|32|0|0|0|0|0|
|最终|new_integration|8|8|0|0|0|0|0|
|最终|tests.unit|472|472|0|0|0|0|0|
|最终|tests.integration|413|413|0|0|0|0|0|
|最终|llm_mcp_experiments|215|215|0|0|0|0|0|

修改前 1,060 项全通过，最终完整单元、集成与离线回归共 1,100 项全通过。新增 32 项单元与 8 项集成已包括在完整套件中，不重复相加。真实 MCP stdio 用 1 项集成用例遍历 7 个技能并核对错误追踪。simulation 子目录没有 test_*.py，单独发现时退出码 5，不能标为通过。

## 实际命令

修改前及最终的完整测试使用相同的 discover 命令。simulation 只在修改前单独检查。

~~~powershell
D:\python\python.exe -X utf8 -B -m unittest discover -s tests/unit -p test_*.py -t .
D:\python\python.exe -X utf8 -B -m unittest discover -s tests/integration -p test_*.py -t .
D:\python\python.exe -X utf8 -B -m unittest discover -s tests/simulation -p test_*.py -t .
D:\python\python.exe -X utf8 -B -m unittest discover -s llm_mcp_experiments -p test_*.py -t .
~~~

新增测试子集使用以下命令。

~~~powershell
D:\python\python.exe -X utf8 -B -m unittest tests.unit.test_urdf_parser tests.unit.test_mjcf_parser tests.unit.test_camera_geometry tests.unit.test_pointcloud_processing tests.unit.test_pointcloud_object_geometry
D:\python\python.exe -X utf8 -B -m unittest tests.integration.test_robot_model_import_contract tests.integration.test_perception_geometry_contract tests.integration.test_mcp_new_skills
~~~

另在副本中执行下列旧新算法对照，退出码 0，独立于上述 unittest 数量。

~~~powershell
D:\python\python.exe -X utf8 -B docs/integration_batches/batch1/compare_legacy.py "C:\Users\lenovo\OneDrive\Documents\ChatGPT\skill-library\.skill-audit\batch1\legacy"
~~~

## 观察与复核

- 两种模型各 5 组构型，独立旋转矩阵与 FK 比较的绝对容差 10⁻¹²。中心差分步长 10⁻⁶，空间雅可比绝对容差 5×10⁻⁹。非零锚点在链尾和链中各有数值测试。
- 20,000 像素在旋转和平移后的相机上往返。背面、越界、非正深度、非有限行、空数组和无效内参均有断言。100,000 点体素处理加 4,096 点近邻检验在新增单元测试中用时约 0.373 秒，在完整单测中约 0.355 秒，无跨设备时限承诺。
- 旧新对照逐项涵盖投影、反投影、体素、直通、离群、平面、PCA、URDF、MJCF。旧投影包含负深度，旧批量反投影丢失原索引。旧 MJCF 缺省角度与文件规范不同。对照脚本不导入到产品运行路径。
- 中间一次完整集成测试运行 405 项，404 通过、1 失败，退出码 1。原因是新平面输出使用了未登记的联合类型。已改为原类型名，在字段语义中注明无拟合时为 null，原测试文件未改动。最终复跑已通过。
- 未执行的环境路径包括可选 SciPy 正向后端、MuJoCo 引擎、SAM3 和真实硬件。这些没有计入通过数。SciPy 缺依赖路径已验证，其他外部系统超出本轮范围。
- [基线运行明细](basetests.json)和[最终运行明细](finaltests.json)记录了每组实际命令、耗时与退出码。

## 交付完整性

按 SHA-256 检查原库、旧库及交付集合。原始 299 个 _runs 文件和 2 个 test_reports_phase2 文件均应逐字节保持一致。交付清单不含自身。工具检查会比较运行时 MCP inputSchema、原 SkillMetadata 和模型接口签名。

~~~powershell
D:\python\python.exe -X utf8 -B docs/integration_batches/batch1/verify_delivery.py --old-root "D:\桌面\robot_skill_lib"
~~~
