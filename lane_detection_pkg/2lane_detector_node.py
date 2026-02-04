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

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector')
        
        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('show_windows', True)
        
        image_topic = self.get_parameter('image_topic').value
        self.show_win = self.get_parameter('show_windows').value

        # 1. 카메라 구독
        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.listener_callback,
            qos_profile_sensor_data)
            
        # 2. 라이다 구독 (화면 표시용)
        self.lidar_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            qos_profile_sensor_data)
            
        self.publisher_ = self.create_publisher(Float32MultiArray, '/lane/target_info', 10)
        
        self.br = CvBridge()
        self.img_width = 480
        self.img_height = 360
        self.frame_skip = 1
        self.frame_count = 0
        
        # 라이다 거리 (초기값: 안전함)
        self.front_min_dist = 99.9
        
        # 물리적 최대 각도 (약 20도)
        self.calc_scale_rad = 20.0 * (np.pi / 180.0)
        
        self.get_logger().info('Lane Detector (Visual Fixed) Started.')

    # === [라이다 데이터 받기] ===
    def lidar_callback(self, msg):
        ranges = msg.ranges
        if len(ranges) > 0:
            # 전방 60도 부채꼴 데이터만 쏙 빼오기
            left = ranges[0:30]
            right = ranges[-30:]
            valid = [r for r in (left + right) if 0.05 < r < 10.0]
            
            if len(valid) > 0:
                self.front_min_dist = min(valid)
            else:
                self.front_min_dist = 99.9

    # === [메인 영상 처리] ===
    def listener_callback(self, data):
        try:
            self.frame_count += 1
            if self.frame_count % self.frame_skip != 0: return
            frame = self.br.imgmsg_to_cv2(data, "bgr8")
        except Exception: return

        # 리사이즈
        frame = cv2.resize(frame, (self.img_width, self.img_height))
        
        # ROI (아래 절반)
        height, width, _ = frame.shape
        roi_h = int(height / 2)
        roi = frame[roi_h:height, 0:width]
        
        # 필터링
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)
        
        # 색상 범위 (사용자 원본 설정값)
        lower_white = np.array([0, 0, 160])
        upper_white = np.array([180, 50, 255])
        lower_yellow = np.array([10, 50, 50])
        upper_yellow = np.array([40, 255, 255])

        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # 노란색 확장해서 지우기
        kernel = np.ones((5, 5), np.uint8)
        mask_yellow = cv2.dilate(mask_yellow, kernel, iterations=2)
        mask_white = cv2.bitwise_and(mask_white, cv2.bitwise_not(mask_yellow))

        # 노란 차선 바깥 지우기 로직
        contours_y, _ = cv2.findContours(mask_yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cy in contours_y:
            area = cv2.contourArea(cy)
            if area > 300: 
                x, y, w, h = cv2.boundingRect(cy)
                cx = x + w // 2
                if cx < width // 2: mask_white[:, :x+w] = 0 
                else: mask_white[:, x:] = 0
                    
        # === Sliding Window (박스 그리기) ===
        num_slices = 9
        slice_height = int(roi.shape[0] / num_slices)
        lane_x, lane_y = [], []
        
        start_slice = mask_white[roi.shape[0]-slice_height : roi.shape[0], :]
        contours, _ = cv2.findContours(start_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_x = None
        if len(contours) > 0:
            center_x = width // 2
            best_c = min(contours, key=lambda c: abs((cv2.moments(c)['m10'] / (cv2.moments(c)['m00'] + 1e-5)) - center_x))
            M = cv2.moments(best_c)
            if M['m00'] > 50:
                current_x = int(M['m10'] / M['m00'])
                lane_x.append(current_x)
                lane_y.append(int(roi.shape[0] - slice_height / 2))
        
        # 박스 색상: 검정 (0, 0, 0)
        box_color = (0, 0, 0)
        margin = 60
        
        if current_x is not None:
            if self.show_win:
                cv2.rectangle(roi, (current_x - margin, roi.shape[0]-slice_height), 
                              (current_x + margin, roi.shape[0]), box_color, 1)

            for i in range(1, num_slices):
                y_start = roi.shape[0] - (i + 1) * slice_height
                y_end = roi.shape[0] - i * slice_height
                
                x_min = max(0, current_x - margin)
                x_max = min(width, current_x + margin)
                
                slice_mask = mask_white[y_start:y_end, x_min:x_max]
                contours, _ = cv2.findContours(slice_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if len(contours) > 0:
                    c = max(contours, key=cv2.contourArea)
                    M = cv2.moments(c)
                    if M['m00'] > 50:
                        local_cx = int(M['m10'] / M['m00'])
                        current_x = local_cx + x_min 
                        
                        lane_x.append(current_x)
                        lane_y.append(int(y_start + slice_height / 2))
                        
                        if self.show_win:
                            cv2.rectangle(roi, (current_x - margin, y_start), 
                                          (current_x + margin, y_end), box_color, 1)
                else:
                    break

        # === 각도 계산 및 전송 ===
        valid = 0.0
        final_angle_rad = 0.0
        
        if len(lane_x) >= 2:
            fit = np.polyfit(lane_y, lane_x, 2)
            target_y = lane_y[-1] 
            target_x = int(fit[0]*target_y**2 + fit[1]*target_y + fit[2])
            
            car_center = width / 2
            dist_x = float(target_x - car_center)
            
            # 라디안 변환
            servo_angle_rad = (dist_x / (width / 2)) * self.calc_scale_rad
            final_angle_rad = float(servo_angle_rad)
            valid = 1.0

            if self.show_win:
                # 목표 지점 표시 (녹색 선)
                cv2.line(roi, (int(car_center), roi.shape[0]), (target_x, target_y), (0, 255, 0), 2)

        # 제어 노드로 전송
        msg = Float32MultiArray()
        msg.data = [valid, final_angle_rad]
        self.publisher_.publish(msg)

        # === [화면 표시] ===
        if self.show_win:
            # 1. ROI 적용
            frame[roi_h:height, 0:width] = roi
            
            # 2. 라이다 거리 표시 (작고 깔끔하게)
            dist_str = f"Lidar: {self.front_min_dist:.2f}m"
            
            # 평소엔 초록색 글씨
            text_color = (0, 255, 0)
            
            # 장애물(0.6m 미만)이면 빨간 글씨 + 경고창
            if self.front_min_dist < 0.6:
                text_color = (0, 0, 255)
                # 경고 박스
                cv2.rectangle(frame, (160, 140), (320, 220), (0, 0, 255), 2)
                cv2.putText(frame, "STOP", (190, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # 좌측 상단 거리 정보 (크기 0.6으로 축소)
            cv2.putText(frame, dist_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3) # 그림자
            cv2.putText(frame, dist_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)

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