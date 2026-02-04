#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
import cv2
import numpy as np
import time
import math

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector')
        
        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('show_windows', True)
        
        image_topic = self.get_parameter('image_topic').value
        self.show_win = self.get_parameter('show_windows').value

        self.subscription = self.create_subscription(
            Image, image_topic, self.listener_callback, qos_profile_sensor_data)
            
        self.lidar_sub = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback, qos_profile_sensor_data)
            
        self.publisher_ = self.create_publisher(Float32MultiArray, '/lane/target_info', 10)
        
        self.br = CvBridge()
        self.img_width = 480
        self.img_height = 360
        self.frame_skip = 1
        self.frame_count = 0
        
        # 라이다 처리 변수
        self.front_min_dist = 99.9  # 제어용 (가장 가까운 거리)
        self.obstacles = []         # 군집화된 장애물 리스트 [(x, y, dist), ...]
        
        # 속도 계산용
        self.prev_dist = 99.9
        self.prev_time = time.time()
        self.rel_speed = 0.0
        
        # 차선 계산용
        self.calc_scale_rad = 20.0 * (np.pi / 180.0)
        
        self.get_logger().info('Lane Detector (Clustering + Zone Filter) Started.')

    # === [라이다 데이터 처리: 좌표변환 -> 필터링 -> 군집화] ===
    def lidar_callback(self, msg):
        ranges = msg.ranges
        if len(ranges) == 0: return

        # 1. 유효한 점들을 (X, Y) 좌표로 변환
        # X: 전방 거리, Y: 좌우 거리 (좌+, 우-)
        points = []
        
        # (1) 왼쪽 0~45도
        for i in range(45):
            r = ranges[i]
            if 0.05 < r < 3.0: # 3m 이내만 일단 계산
                theta = math.radians(i)
                x = r * math.cos(theta)
                y = r * math.sin(theta)
                points.append((x, y))

        # (2) 오른쪽 -45~0도 (인덱스 315~359)
        n = len(ranges)
        for i in range(n-45, n):
            r = ranges[i]
            if 0.05 < r < 3.0:
                theta = math.radians(i - n) # 음수 각도
                x = r * math.cos(theta)
                y = r * math.sin(theta)
                points.append((x, y))

        # 2. 흰색 박스 영역 필터링 (ROI)
        # 조건: 앞쪽(X) 0~1.5m, 좌우(Y) -0.2~0.2m (폭 40cm)
        roi_points = []
        for p in points:
            x, y = p
            if 0.0 < x < 1.5 and -0.2 < y < 0.2:
                roi_points.append((x, y))

        # 3. 군집화 (Clustering) - 5cm 이내 점들을 하나로 묶기
        clusters = []
        if len(roi_points) > 0:
            # X축 기준 정렬 (가까운 순서대로)
            roi_points.sort(key=lambda p: p[0])
            
            current_cluster = [roi_points[0]]
            
            for i in range(1, len(roi_points)):
                p1 = current_cluster[-1]
                p2 = roi_points[i]
                
                # 두 점 사이 거리 계산
                dist = math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
                
                if dist < 0.05: # 5cm 이내면 같은 물체로 간주
                    current_cluster.append(p2)
                else:
                    # 거리 멀어지면 이전 클러스터 저장하고 새로 시작
                    clusters.append(current_cluster)
                    current_cluster = [p2]
            
            clusters.append(current_cluster) # 마지막 클러스터 추가

        # 4. 장애물 대표값(중심점) 추출
        self.obstacles = []
        min_d = 99.9
        
        for cluster in clusters:
            if len(cluster) < 3: continue # 점 3개 미만은 노이즈로 보고 무시
            
            # 평균 좌표 (Centroid) 계산
            sum_x = sum(p[0] for p in cluster)
            sum_y = sum(p[1] for p in cluster)
            avg_x = sum_x / len(cluster)
            avg_y = sum_y / len(cluster)
            
            # 거리
            d = math.sqrt(avg_x**2 + avg_y**2)
            if d < min_d: min_d = d
            
            self.obstacles.append((avg_x, avg_y, d))
            
        self.front_min_dist = min_d

    # === [카메라 처리] ===
    def listener_callback(self, data):
        # 속도 계산 (가장 가까운 장애물 기준)
        current_time = time.time()
        dt = current_time - self.prev_time
        if dt > 0.05:
            if self.front_min_dist < 10.0 and self.prev_dist < 10.0:
                dist_diff = self.front_min_dist - self.prev_dist
                if abs(dist_diff) < 1.0: 
                    self.rel_speed = dist_diff / dt
            self.prev_dist = self.front_min_dist
            self.prev_time = current_time

        try:
            self.frame_count += 1
            if self.frame_count % self.frame_skip != 0: return
            frame = self.br.imgmsg_to_cv2(data, "bgr8")
        except Exception: return

        frame = cv2.resize(frame, (self.img_width, self.img_height))
        
        # --- (차선 인식 로직: 기존과 동일) ---
        roi_h = int(self.img_height / 2)
        roi = frame[roi_h:, :]
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)
        mask_white = cv2.inRange(hsv, (0, 0, 160), (180, 50, 255))
        mask_yellow = cv2.inRange(hsv, (10, 50, 50), (40, 255, 255))
        mask_yellow = cv2.dilate(mask_yellow, np.ones((5, 5), np.uint8), iterations=2)
        mask_white = cv2.bitwise_and(mask_white, cv2.bitwise_not(mask_yellow))

        contours_y, _ = cv2.findContours(mask_yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cy in contours_y:
            if cv2.contourArea(cy) > 300: 
                x, y, w, h = cv2.boundingRect(cy)
                cx = x + w // 2
                if cx < self.img_width // 2: mask_white[:, :x+w] = 0 
                else: mask_white[:, x:] = 0
        
        # Sliding Window
        num_slices = 9
        slice_height = int(roi.shape[0] / num_slices)
        lane_x, lane_y = [], []
        start_slice = mask_white[roi.shape[0]-slice_height : roi.shape[0], :]
        contours, _ = cv2.findContours(start_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_x = None
        if len(contours) > 0:
            center_x = self.img_width // 2
            best_c = min(contours, key=lambda c: abs((cv2.moments(c)['m10'] / (cv2.moments(c)['m00'] + 1e-5)) - center_x))
            M = cv2.moments(best_c)
            if M['m00'] > 50:
                current_x = int(M['m10'] / M['m00'])
                lane_x.append(current_x)
                lane_y.append(int(roi.shape[0] - slice_height / 2))
        
        lane_box_color = (0, 0, 0) # 검정색
        margin = 60
        if current_x is not None:
            if self.show_win: cv2.rectangle(roi, (current_x - margin, roi.shape[0]-slice_height), (current_x + margin, roi.shape[0]), lane_box_color, 2)
            for i in range(1, num_slices):
                y_start = roi.shape[0] - (i + 1) * slice_height
                y_end = roi.shape[0] - i * slice_height
                x_min, x_max = max(0, current_x - margin), min(self.img_width, current_x + margin)
                slice_mask = mask_white[y_start:y_end, x_min:x_max]
                contours, _ = cv2.findContours(slice_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if len(contours) > 0:
                    c = max(contours, key=cv2.contourArea)
                    M = cv2.moments(c)
                    if M['m00'] > 50:
                        current_x = int(M['m10'] / M['m00']) + x_min
                        lane_x.append(current_x)
                        lane_y.append(int(y_start + slice_height / 2))
                        if self.show_win: cv2.rectangle(roi, (current_x - margin, y_start), (current_x + margin, y_end), lane_box_color, 2)
                else: break

        valid = 0.0
        final_angle_rad = 0.0
        if len(lane_x) >= 2:
            fit = np.polyfit(lane_y, lane_x, 2)
            target_y = lane_y[-1] 
            target_x = int(fit[0]*target_y**2 + fit[1]*target_y + fit[2])
            dist_x = float(target_x - (self.img_width / 2))
            final_angle_rad = float((dist_x / (self.img_width / 2)) * self.calc_scale_rad)
            valid = 1.0
            if self.show_win: cv2.line(roi, (int(self.img_width/2), roi.shape[0]), (target_x, target_y), (0, 255, 0), 2)

        msg = Float32MultiArray()
        msg.data = [valid, final_angle_rad]
        self.publisher_.publish(msg)

        # === [화면 표시 로직] ===
        if self.show_win:
            frame[roi_h:, :] = roi
            
            # 1. 흰색 사다리꼴 박스 (감지 영역) 그리기
            # 영역: 전방 0~1.5m, 폭 40cm (+-20cm)
            cx = self.img_width // 2
            bottom_y = self.img_height      # 0m
            top_y = self.img_height // 2    # 1.5m
            
            # 원근감 표현 (화면 하단은 넓게, 상단은 좁게)
            # 폭 40cm를 화면 픽셀로 대략 매핑
            w_bottom = 200 # 바닥쪽 폭
            w_top = 60     # 먼쪽 폭
            
            pts = np.array([
                [cx - w_bottom//2, bottom_y],
                [cx - w_top//2,    top_y],
                [cx + w_top//2,    top_y],
                [cx + w_bottom//2, bottom_y]
            ], np.int32)
            
            cv2.polylines(frame, [pts], True, (255, 255, 255), 2)

            # 2. 군집화된 장애물 그리기 (공 모양)
            for obs in self.obstacles:
                ox, oy, dist = obs # 실제 미터 좌표 (x:전방, y:좌우)
                
                # 좌표 변환: 실제(m) -> 화면(pixel)
                # Y축 (전방 거리): 0 -> bottom_y, 1.5 -> top_y
                ratio_y = ox / 1.5
                draw_y = int(bottom_y - (ratio_y * (bottom_y - top_y)))
                
                # X축 (좌우 위치): -0.2 -> 왼쪽, 0.2 -> 오른쪽
                # 해당 높이에서의 사다리꼴 폭 계산
                current_w = w_bottom - (ratio_y * (w_bottom - w_top))
                # 비율: oy가 0이면 중앙, -0.2면 왼쪽 끝
                ratio_x = oy / 0.2 # -1.0 ~ 1.0
                draw_x = cx - int(ratio_x * (current_w / 2))
                
                # 그리기 제한 (화면 밖으로 나가는 것 방지)
                draw_x = max(0, min(self.img_width, draw_x))
                draw_y = max(top_y, min(bottom_y, draw_y))
                
                # 색상 및 정보
                if dist < 0.6:
                    color = (0, 0, 255) # 빨강 (위험)
                    status = "STOP"
                else:
                    color = (255, 0, 0) # 파랑 (안전)
                    status = "OBJ"
                    
                # 공 그리기
                cv2.circle(frame, (draw_x, draw_y), 20, color, -1)
                
                # 텍스트
                cv2.putText(frame, f"{dist:.2f}m", (draw_x+25, draw_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # 가장 가까운 물체에만 속도 표시
                if dist == self.front_min_dist:
                    cv2.putText(frame, f"{self.rel_speed:.1f}m/s", (draw_x+25, draw_y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    if dist < 0.6:
                        cv2.putText(frame, status, (draw_x-25, draw_y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 3)

            cv2.imshow("Lane Detector", frame)
            cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = LaneDetector()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()