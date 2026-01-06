#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[1]:


import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

path = "C:/Users/19813/Desktop/faces" 

images = []
print("正在读取照片...")


for file in os.listdir(path):

    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(path, file)
        img = cv2.imread(img_path)

        if img is not None:

            img = cv2.resize(img, (512, 512))

            images.append(img.astype(float))
            print(f"已读取: {file}")


if len(images) > 0:
    mean_face = np.mean(images, axis=0).astype(np.uint8)

    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(mean_face, cv2.COLOR_BGR2RGB))
    plt.title("My Composite Celebrity Face")
    plt.axis('off') 
    plt.show()


    cv2.imwrite("C:/Users/19813/Desktop/result_face.jpg", mean_face)
    print("\n恭喜！合成成功。结果已保存到你的桌面，名为 result_face.jpg")
else:
    print("\n没找到照片！请检查：")
    print(f"1. 桌面上的 faces 文件夹里是否有照片？")
    print(f"2. 照片的文件后缀是不是 .jpg 或 .png？")


# In[2]:


import cv2
import os

# 1. 你的视频文件夹路径（按照你给我的填好了）
video_folder = r"C:\Users\19813\Desktop\Test_video"
# 请确保这个文件夹里有一个 mp4 视频，如果没有，请改下面这个文件名
video_filename = "video.mp4" 

# 拼接成完整的视频文件路径
video_path = os.path.join(video_folder, video_filename)

# 2. 设置输出图片的文件夹（存到桌面的 frames 文件夹里）
output_folder = r"C:\Users\19813\Desktop\video_frames"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 3. 读取视频
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"❌ 报错：无法打开视频！请检查 {video_path} 是否正确。")
    print("提示：请确认文件夹里那个视频的名字是不是叫 test.mp4，如果不是，请在代码里改一下。")
else:
    # 获取视频帧率 (FPS)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"✅ 视频打开成功！FPS 为: {fps} (每秒 {fps} 帧)")

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # 视频读完就退出

        # 4. 每秒保存一帧 (当帧数能被 FPS 整除时)
        if frame_count % fps == 0:
            save_path = os.path.join(output_folder, f"frame_{saved_count:03d}.jpg")
            cv2.imwrite(save_path, frame)
            saved_count += 1
            print(f"已保存第 {saved_count} 秒的画面")

        frame_count += 1

    cap.release()
    print(f"\n🎉 任务完成！共保存了 {saved_count} 张图片到 {output_folder}")


# In[ ]:




