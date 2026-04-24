import cv2
import mediapipe as mp
import numpy as np
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils



def rotate(points, ax, ay):
    rx = np.array([
        [1, 0, 0],
        [0, np.cos(ax), -np.sin(ax)],
        [0, np.sin(ax), np.cos(ax)]
    ])

    ry = np.array([
        [np.cos(ay), 0, np.sin(ay)],
        [0, 1, 0],
        [-np.sin(ay), 0, np.cos(ay)]
    ])

    return np.dot(points, rx).dot(ry)


def draw_cube(frame, cx, cy, size, ax, ay):
    points = np.array([
        [-1,-1,-1], [1,-1,-1],
        [1,1,-1], [-1,1,-1],
        [-1,-1,1], [1,-1,1],
        [1,1,1], [-1,1,1]
    ]) * size

    rotated = rotate(points, ax, ay)

    projected = []
    distance = 700

    projected = []
    for p in rotated:
        z = p[2]

        factor = distance / (distance + z)

        x = int(cx + p[0] * factor)
        y = int(cy + p[1] * factor)

        projected.append((x, y))

    edges = [
        (0,1),(1,2),(2,3),(3,0),
        (4,5),(5,6),(6,7),(7,4),
        (0,4),(1,5),(2,6),(3,7)
    ]

    for e in edges:
        cv2.line(frame, projected[e[0]], projected[e[1]], (0,255,255), 2)

    for e in edges:
        cv2.line(frame, projected[e[0]], projected[e[1]], (255,255,255), 2)
    
    


prev_x, prev_y = 0.0, 0.0
smooth_pos = 0.15
smooth_angle = 0.1
smooth_size = 0.15
angle_x, angle_y = 0.0, 0.0
prev_size = 80.0
distance = 100
first_detection = True
prev_raw_x, prev_raw_y = 0, 0
vel_x, vel_y = 0, 0
current_hand_id = None
cube_x, cube_y = 400, 300   # start center
cube_vx, cube_vy = 0, 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    h, w, _ = frame.shape
    grab = False

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        thumb = hand_landmarks.landmark[4]
        index = hand_landmarks.landmark[8]
        tx, ty = int(thumb.x * w), int(thumb.y * h)
        ix, iy = int(index.x * w), int(index.y * h)
        distance = ((tx - ix)**2 + (ty - iy)**2) ** 0.5

        if distance < 40:
            grab = True
        else:
            grab = False

        wrist = hand_landmarks.landmark[0]
        middle_mcp = hand_landmarks.landmark[9]
        middle_tip = hand_landmarks.landmark[12]

        raw_cx = (wrist.x + middle_mcp.x) / 2 * w
        raw_cy = (wrist.y + middle_mcp.y) / 2 * h

        dx = raw_cx - prev_raw_x
        dy = raw_cy - prev_raw_y    
        prev_raw_x, prev_raw_y = raw_cx, raw_cy

        if first_detection:
            prev_x, prev_y = raw_cx, raw_cy
            first_detection = False

        prev_x += (raw_cx - prev_x) * smooth_pos
        prev_y += (raw_cy - prev_y) * smooth_pos
        cx_draw = int(prev_x)
        cy_draw = int(prev_y)

        
        if grab:
            cube_vx += dx * 0.04
            cube_vy += dy * 0.04
            cube_x += (cx_draw - cube_x) * 0.15
            cube_y += (cy_draw - cube_y) * 0.15

# --- UPDATE POSITION ---
        cube_x += cube_vx
        cube_y += cube_vy
        cube_vx *= 0.85
        cube_vy *= 0.85

        cube_x = max(0, min(w, cube_x))
        cube_y = max(0, min(h, cube_y))

        hand_id = id(hand_landmarks)

        if current_hand_id is None:
            current_hand_id = hand_id

        if hand_id != current_hand_id:
            vel_x += dx * 0.05
            vel_y += dy * 0.05
            current_hand_id = hand_id

        if first_detection:
            prev_x, prev_y = raw_cx, raw_cy
            first_detection = False

        prev_x += (raw_cx - prev_x) * smooth_pos
        prev_y += (raw_cy - prev_y) * smooth_pos
        cx_draw = int(prev_x)
        cy_draw = int(prev_y)

        dx_s = (wrist.x - middle_tip.x) * w
        dy_s = (wrist.y - middle_tip.y) * h
        raw_size = np.clip(np.sqrt(dx_s**2 + dy_s**2) * 0.8, 40, 250)
        prev_size += (raw_size - prev_size) * smooth_size
        size = int(prev_size)

        vel_x = vel_x * 0.85 + dx * 0.0015
        vel_y = vel_y * 0.85 + dy * 0.0015
        vel_x = max(min(vel_x, 0.1), -0.1)
        vel_y = max(min(vel_y, 0.1), -0.1)
        angle_y += vel_x
        angle_x += vel_y


        draw_cube(frame, int(cube_x), int(cube_y), size, angle_x, angle_y)        
        cv2.circle(frame, (cx_draw, cy_draw), 10, (0, 255, 0), -1)

    cv2.imshow("Wizard's Cube - Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()