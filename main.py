from ultralytics import YOLO
import cv2

model = YOLO("/home/polina/Work/CarDamage/runs/segment/runs/car_damage_seg/vehide_via_damage_seg-2/weights/best.pt")

img_path = "/home/polina/Work/data/car_damage_test/amit_damage_2.jpg"

results = model.predict(
    source=img_path,
    conf=0.15,
    imgsz=1024,
    device=0,
    save=True,
    project="/home/polina/Work/CarDamage/output"
)

res = results[0]

# визуализация
img = res.plot()

cv2.imshow("result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
