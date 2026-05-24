如何使用深度学习框架目标检测算法yolov5模型训练森林火灾航拍无人机红外检测数据集 红外火灾检测数据集的训练及应用 基于训练好的模型来构建红外火灾检测系统。
@[toc]
以下文字及代码仅供参考学习。
森林火灾航拍红外检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/53af13ab878c44599fb264fef04c196c.png)

2000张 2类
names: ['fire', 'smoke']
names: ['火', '烟']
2000张 按8:1:1比例划分
train：1600张，val：200张，test：200张
标注文件为YOLO适用的txt格式。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/65bef89019054217bb003415e9da415c.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c5a9051980864b5aabd12a1ba7f2207f.png)

### 1. 数据集组织

首先，你需要将数据集按照指定的比例（8:1:1）划分为训练集、验证集和测试集，并且在每个集合中保持两个类别的分布尽量均匀。

- 创建三个文件夹：`train`, `val`, `test`
- 在每个文件夹下创建两个子文件夹：`images` 和 `labels`，分别存放图片和对应的标签文件。
- 将图像和其对应的标注文件按类别和分配比例移动到相应的文件夹中。

### 2. 标注文件准备

确保YOLO格式的标注文件已经准备好。每个标注文件应该与对应的图像具有相同的文件名，但扩展名为`.txt`。每个标注文件包含多行，每行代表一个对象，格式如下：

```
<class_index> <x_center> <y_center> <width> <height>
```

其中，`<class_index>`是类别的索引（例如，`0`表示火，`1`表示烟），其他参数是以图像宽度和高度为单位的归一化值。

### 3. 创建YOLO配置文件

为了使用YOLO进行训练，需要创建一些必要的配置文件：

- **数据配置文件 (`data.yaml`)**：定义数据集路径、类别数及类别名称。
  
    ```yaml
    train: ./data/train/images
    val: ./data/val/images
    test: ./data/test/images
    
    nc: 2 # 类别数量
    names: ['fire', 'smoke'] # 类别名称
    ```

- **模型配置文件**：根据所使用的YOLO版本（如YOLOv5），调整模型配置文件中的参数，比如类别数(`nc`)、锚点(`anchors`)等。

### 4. 模型训练

使用适当的命令开始训练过程。对于YOLOv5，可以使用如下命令：

```bash
python train.py --img 640 --batch 16 --epochs 50 --data data.yaml --cfg yolov5s.yaml --weights yolov5s.pt
```

上述命令中：
- `--img` 设置输入图像尺寸，
- `--batch` 设置批量大小，
- `--epochs` 设置训练周期数，
- `--data` 指定数据配置文件路径，
- `--cfg` 指定模型配置文件路径，
- `--weights` 可选地设置预训练权重文件路径。

### 5. 验证和测试

完成训练后，你可以使用验证集和测试集来评估模型性能。通常可以通过以下命令进行：

```bash
# 使用验证集评估
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml --img 640

# 使用测试集评估
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml --img 640 --task test
```

根据训练好的模型建立红外火灾检测系统，包括环境搭建、模型加载、推理过程实现以及系统的部署。这里以YOLOv5为例，介绍如何基于训练好的模型来构建一个红外火灾检测系统。

### 1. 环境搭建

确保你的环境中安装了必要的依赖库。可以使用以下命令安装Ultralytics YOLOv5和其他需要的库：

```bash
pip install ultralytics
```

如果你需要处理红外图像或视频流，可能还需要安装OpenCV：

```bash
pip install opencv-python-headless
```

### 2. 加载预训练模型

首先加载你已经训练好的模型（例如`best.pt`）。

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('path/to/your/best.pt')
```

### 3. 实现推理过程

编写代码以处理输入的红外图像或视频流，并使用模型进行预测。下面是一个简单的例子，演示如何处理单张图像：

```python
import cv2

def detect_fire_infrared(image_path):
    # 加载图像
    img = cv2.imread(image_path)
    
    # 使用模型进行预测
    results = model(img)  # 返回的结果包含边界框、置信度等信息
    
    # 遍历每个检测结果
    for result in results:
        boxes = result.boxes  # 获取所有检测到的对象的边界框
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), box.cls.item()]
            label = 'fire' if class_id == 0 else 'smoke'
            print(f"Detected {label} at ({x1}, {y1}) - ({x2}, {y2}), Confidence: {confidence}")
            
            # 在原图上绘制边界框和标签（可选）
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(img, f'{label}: {confidence:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    
    # 显示结果图像（可选）
    cv2.imshow('Infrared Fire Detection', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

如果需要实时处理红外视频流，可以对上述代码稍作修改：

```python
cap = cv2.VideoCapture('infrared_video.mp4')  # 或者使用数字索引如0来捕获摄像头视频流

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 使用模型进行预测
    results = model(frame)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), box.cls.item()]
            label = 'fire' if class_id == 0 else 'smoke'
            
            # 绘制边界框和标签
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}: {confidence:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    
    # 显示帧
    cv2.imshow('Infrared Fire Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```


