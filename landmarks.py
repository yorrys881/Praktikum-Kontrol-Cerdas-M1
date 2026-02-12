import cv2
import mediapipe

capture = cv2.VideoCapture(0)
mediapipehand = mediapipe.solutions.hands

# Ubah Set max_num_hands menjadi 2 agar dapat mendeteksi 2 tangan
tangan = mediapipehand.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5, #minimal 50% sebelum menganggap objek itu benar terdeteksi.
    min_tracking_confidence=0.5
)

mpdraw = mediapipe.solutions.drawing_utils

while True:
    success, img = capture.read()
    if not success:
        print("Webcam tidak terbaca")
        break

    img = cv2.flip(img, 1)  # Agar tampilan tidak flip
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = tangan.process(imgRGB)

    # Menampilkan Landmarks
    if results.multi_hand_landmarks:
        for titiktangan in results.multi_hand_landmarks:
            mpdraw.draw_landmarks(img, titiktangan, mediapipehand.HAND_CONNECTIONS)


    # Menampilkan Label Tangan (Kanan/Kiri)
    if results.multi_handedness:
        for i, hand in enumerate(results.multi_handedness):
            # Mendapatkan label tangan (Left/Right)
            label = hand.classification[0].label

            # Mengatur posisi teks agar tidak bertumpuk jika ada 2 tangan
            y_pos = 50 + (i * 50)

            color = (255, 0, 0) if label == "Left" else (0, 0, 255)

            cv2.putText(img, f"Tangan: {label}", (50, y_pos),
                        cv2.FONT_HERSHEY_PLAIN, 2, color, 2)

    cv2.imshow("Multi Hand Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()