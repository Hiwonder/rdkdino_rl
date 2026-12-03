# RDK Dino 与 Wonderduck 模型查看器

在工作树根目录运行以下命令。

```bash
npm ci --prefix scripts/rdk_dino_model_view
uv run scripts/view_rdk_dino_model.py
uv run scripts/view_wonderduck_model.py
```

在独立终端启动所需的查看器。两页可以同时打开，默认地址分别为 [RDK Dino](http://127.0.0.1:8765/) 和 [Wonderduck](http://127.0.0.1:8766/)。改用其他端口时，在启动命令后加 `--port 8767`。页面需要支持 WebGL 2 的浏览器，Three.js 从本地加载。

- **显示**可切换外观、碰撞和叠加。接触配置可切换行走、地面和全部。叠加图例用青色标识可与地面接触的凸包，紫色标识仅用于自碰撞的凸包。
- **选择构件**可直接点模型，也可按部位展开列表，或搜索部件名、刚体或几何编号。选中件呈金色，可聚焦放大或单独显示。叠加模式可切换点选优先项，便于检查壳体里面的碰撞体。
- **质量与质心**显示在视图左上角和选中详情里，单位为 g 和 HOME 世界坐标 mm。质心可切换隐藏、整机、刚体或器件。打开质心时会突出选中项的标记。点击碰撞体可检查所属刚体的质量和质心。脚部等固定帧会标明惯性所属的刚体。
- **视角**可拖动旋转、右键拖动平移、滚轮缩放。按 Esc 取消选择。点击复位视角回到全机。

两个入口分别编译当前工作树中的 MuJoCo 场景和接触配置，碰撞图层显示 HOME 姿态下的实际凸包。刚体与整机的质量和质心来自编译后的模型。[RDK Dino 场景](../../src/mjlab_microduck/rdk_dino/robot/rdk_dino/mujoco/scene.xml) · [Wonderduck 场景](../../src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/scene.xml)

RDK Dino 器件读数来自仓库内的质量与质心记录。只有质量的早期记录会使用当前外观网格估算质心。Wonderduck 器件质量沿用 Rhino 称重记录，质心按当前外观网格估算，PCB 附近小件显示暂无质量记录。闭合且绕向一致的网格采用均匀体积估算，其他网格采用均匀表面积估算。更新模型资源或称重记录后可重启查看器刷新。[RDK Dino 质量与质心记录](../../rdk_dino_current_mass_new.md) · [Wonderduck 器件记录](../view_wonderduck_model.py)
