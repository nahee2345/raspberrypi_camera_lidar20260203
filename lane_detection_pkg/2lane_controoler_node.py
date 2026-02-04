#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float32
from sensor_msgs.msg import LaserScan
import numpy as np

class LaneController(Node):
    def __init__(self):
        super().__init__('lane_controller')
        
        # 1. 카메라 정보 구독 (차선 각도)
        self.sub_lane = self.create_subscription(
            Float32MultiArray, '/lane/target_info', self.on_lane_data, 10
        )

        # 2. 라이다 정보 구독 (거리)
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.on_lidar_data, 10
        )
        
        self.pub_steer = self.create_publisher(Float32, '/pure_steer_cmd', 10)
        self.pub_drive = self.create_publisher(Float32, '/pure_drive_cmd', 10)
        
        # === [속도 제어 설정] ===
        self.straight_rad = 0.06      # 직진 기준 (이하일 때 최고속도)
        self.stop_rad = 0.25          # 급커브 기준 (이상일 때 정지)
        
        self.max_speed = 3.0          # 직진 속도
        self.corner_speed = 1.5       # 코너 속도
        
        # === [장애물 감지 설정] ===
        self.obstacle_dist = 0.6      # 0.6m 이내 장애물 감지 시 정지
        self.front_min_dist = 99.9    # 전방 거리 초기화
        
        self.get_logger().info("Fusion Controller Started (Cam + Lidar)")

    # === [라이다 콜백] 장애물 거리 업데이트 ===
    def on_lidar_data(self, msg):
        # RPLiDAR는 보통 배열의 0번 인덱스가 '정면'일 수 있지만, 
        # 모델에 따라 뒤집혀 있을 수 있으니 실행 후 확인 필요.
        # 여기서는 0도(정면) 기준 좌우 30도 데이터를 봅니다.
        
        ranges = msg.ranges
        n = len(ranges)
        
        # 전방 60도 부채꼴 (0~30도 + 330~360도)
        # 데이터가 너무 적을 수 있으니 안전하게 앞뒤로 가져옴
        if n > 0:
            front_left = ranges[0:30]
            front_right = ranges[-30:]
            front_ranges = front_left + front_right
            
            # 유효한 거리 값(0.05m ~ 10m)만 필터링
            valid_ranges = [r for r in front_ranges if r > 0.05 and r < 10.0]
            
            if len(valid_ranges) > 0:
                self.front_min_dist = min(valid_ranges)
            else:
                self.front_min_dist = 99.9

    # === [메인 제어 루프] (카메라 데이터 들어올 때마다 판단) ===
    def on_lane_data(self, msg):
        if len(msg.data) < 2: return
        
        valid = bool(msg.data[0])
        angle_rad = msg.data[1]

        steer_cmd_rad = 0.0
        drive_cmd = 0.0

        # [우선순위 1] 장애물 감지 -> 긴급 정지
        if self.front_min_dist < self.obstacle_dist:
            self.get_logger().warn(f"🚨 장애물 발견! 거리: {self.front_min_dist:.2f}m")
            drive_cmd = 0.0
            steer_cmd_rad = float(angle_rad) # 핸들은 유지 (회피 로직 가능)

        # [우선순위 2] 차선 주행 로직
        elif valid:
            steer_cmd_rad = float(angle_rad)
            current_abs_rad = abs(angle_rad)
            
            if current_abs_rad >= self.stop_rad:
                # 급커브(0.25 rad 이상) -> 정지
                drive_cmd = 0.0
            elif current_abs_rad <= self.straight_rad:
                # 직진(0.06 rad 이하) -> 고속
                drive_cmd = self.max_speed
            else:
                # 코너 -> 감속
                drive_cmd = self.corner_speed
            
        else:
            # 차선 안 보임 -> 정지
            steer_cmd_rad = 0.0
            drive_cmd = 0.0

        self.pub_steer.publish(Float32(data=steer_cmd_rad))
        self.pub_drive.publish(Float32(data=float(drive_cmd)))

def main(args=None):
    rclpy.init(args=args)
    node = LaneController()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()