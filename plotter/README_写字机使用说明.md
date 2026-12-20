# Anycubic Vyper Mac 写字机使用说明

所有命令均在终端中先进入目录：
```zsh
cd "/Users/link/Downloads/打印机/plotter"
```

## 1. 检查连接（不移动电机）
```zsh
./run_plotter.sh status
```
自动识别 `/dev/cu.usbserial-*` 并显示 Marlin 固件版本、当前坐标与限位状态。

## 2. 装纸 + 键盘交互对刀（找准笔尖触纸点）
1. 用美纹纸/磁贴把纸平铺固定在打印床上，装好笔夹和中性笔。
2. 启动键盘对刀：
```zsh
./run_plotter.sh calibrate
```
- `W/S/A/D`：前后左右移动；`U/J`：抬笔 / 落笔
- `1/2/3/4`：切换步距（`0.2 / 1 / 5 / 20 mm`）
- `H`：全轴归零（`G28`）；`T`：测试抬笔 +4mm 再落回
- 把笔尖移动到**纸张左下角**并**轻轻接触纸面**，按 **`Q`** 保持位置退出（如需先抬笔换纸再按 **`E`**）。

## 3. 直接书写中英文文字
先预览（不发机器）：
```zsh
./run_plotter.sh text "你好 Vyper!\n2026 写字机" --width 120 --font light --preview preview.png
```
确认预览无误，加 `--run` 现场开写：
```zsh
./run_plotter.sh text "你好 Vyper!\n2026 写字机" --width 120 --font light --run
```
- `--font` 可选：`light`（细黑，默认）、`hei`（中黑）、`song`（宋体）、`sans`（冬青黑体）、`arial`
- **实心斜线填充**（大字效果极佳）：加 `--fill 0.6`（0.5mm 笔芯推荐 `0.5~0.6`）
  ```zsh
  ./run_plotter.sh text "稳!" --width 60 --font hei --fill 0.6 --run
  ```

## 4. 书写 SVG 矢量图
```zsh
./run_plotter.sh svg sample_logo.svg --width 80 --preview preview_svg.png --run
```

## 5. 内置校准 / 测试图
可选：`grid`（60×60mm 校准网格）、`star`（五角星）、`spiral`（螺旋）、`hello`（中英文示例）：
```zsh
./run_plotter.sh demo grid --run
```

## 6. A3 / A4 大幅面自动分区拼接模式（专为 Vyper 245×245mm 行程优化）
Anycubic Vyper 实际有效行程为 `245×245 mm`，而 A3 纸为 **`297×420 mm`**。脚本内置自动分区裁剪、**横向画面自动旋转 90° 竖向进纸**（避免 420mm 宽纸卡住 Vyper 两侧 Z 龙门立柱）、以及**接缝处 3mm 十字对位标记 `+`** 与交互引导对刀：

```zsh
# 1) A3 竖版满版海报（自动 2×2 分区）
./run_plotter.sh text "A3 海报测试\nVyper 写字机\n297×420 mm\n全自动拼接" --paper a3 --font hei --run

# 2) A3 横版宽幅（自动逆时针旋转 90° 落到 297×420 竖放纸上，经常只需 1×2 移一次纸！）
./run_plotter.sh text "ANYCUBIC VYPER\nA3 横幅" --paper a3-landscape --font hei --fill 1.0 --run

# 3) A3 满版 SVG 矢量图
./run_plotter.sh svg your_art.svg --paper a3 --margin 15 --run

# 4) 单独补写某一区（比如第 2 区断墨重画）
./run_plotter.sh svg your_art.svg --paper a3 --tile 2 --run
```
- **A3 放纸建议**：始终把 A3 纸**竖着放**（短边 297mm 沿 X 轴穿过 Z 龙门，长边 420mm 沿 Y 轴随热床前后移动）；热床下方/前后放两张硬卡纸或亚克力垫板托住多出来的纸尾，防止下垂起皱。
- **零尺子高精度对位**：上一区画完会在接缝处自动画一个微小 `+` 十字；移纸后按引导输入 `c` 进入键盘点动，把笔尖直接对准那个 `+` 中心，按 `Q` 退出再按回车即可无缝续画！不需要十字标记时可加 `--no-reg-marks`。
- 可选参数：`--paper a3 | a3-landscape | a4 | a4-landscape`、`--margin 15`（四周留白 mm）、`--tile-layout auto | 1x2 | 2x2`、`--tile 1,3`、`--align center | bottom-left`。

## 7. 福州大学 A3 科实验报告专用模式 (`fzu`)
直接编辑内容模板 [fzu_report_example.json](file:///Users/link/Downloads/打印机/plotter/fzu_report_example.json)（填好 `subject/major/grade/student_id/class_name/group/name/year/month/day/partner/title/purpose/instruments/principle/right_page`），即可自动精准对齐全部印刷下划线，生成真实模板叠底预览图并书写：

```zsh
# 1) 先生成「福州大学模板叠底预览图」检查每个空有没有对齐（不发机器）
./run_plotter.sh fzu fzu_report_example.json --font hand --preview my_report.png

# 2) 推荐：对折 A4 模式开写（把 A3 沿中缝对折，左页免尺子对准「_____ 专业」下划线最左端点，写完翻面写右页）
./run_plotter.sh fzu fzu_report_example.json --font hand --run

# 3) 只写左页 / 只写右页 / 换楷体 / 微调印刷偏位
./run_plotter.sh fzu fzu_report_example.json --page left --font kai --dx 1.0 --dy -0.5 --run

# 4) 整张 A3 不折叠摊平模式（自动旋转 90° 竖向进纸 + 2×2 十字对位拼接）
./run_plotter.sh fzu fzu_report_example.json --mode flat --font hand --run
```
- 手写字体 `--font` 可选：`hand`（macOS 翩翩手写体，默认）、`kai`（楷体）、`xingkai`（行楷）、`lingwai`（手写风）、`light`、`song`。
- `--humanize 0.6`：控制拟人手写微抖动（`0` 为工整机械，`0.6` 最自然）。
- 左页 `principle` 写满时会自动无缝延续到右页顶部，且自动避开右下角 `教师（签名）/ 年月日` 区域。

## 8. 常用微调参数 & 安全提示
- `--pen-down -0.3`：如果局部出墨偏淡，可把落笔 Z 设为 `-0.2 ~ -0.5` 增加笔尖下压。
- `--pen-up 4.0`：抬笔高度（mm），纸面较翘时可加大到 `6.0`。
- `--draw-speed 1800`：书写速度（mm/min），圆珠笔/钢笔可降到 `1200`，快写可调到 `2400`。
- **随时按 `Ctrl + C`**：立即发送 `M410` 急停并自动抬笔 `+12 mm`，防止笔尖停在纸上渗墨。
- 每次运行都会把实际 G-code 保存到同目录（默认 `last_*.gcode`，也可用 `-o my.gcode` 指定），可用 `./run_plotter.sh stream my.gcode` 重复书写。
