#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float32, Int32
from sensor_msgs.msg import LaserScan
import math

class LaneController(Node):
    def __init__(self):
        super().__init__('lane_controller')
        
        # 1. 카메라 정보 구독 (Radian으로 들어옴)
        self.sub_lane = self.create_subscription(
            Float32MultiArray, '/lane/target_info', self.on_lane_data, 10
        )

        # 2. 라이다 정보 구독
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.on_lidar_data, 10
        )
        
        # === [토픽 타입 설정] ===
        # 조향: Int32 (각도 Degree, 정수)
        self.pub_steer = self.create_publisher(Int32, '/pure_steer_cmd', 10)
        # 속도: Float32 (소수점)
        self.pub_drive = self.create_publisher(Float32, '/pure_drive_cmd', 10)
        
        # === [판단 기준: 도(Degree) 단위] ===
        # 0.06 rad -> 약 3.4도 -> 정수 4도로 설정
        self.straight_deg = 3      # 4도 이내면 직진으로 판단
        
        # 0.25 rad -> 약 14.3도 -> 정수 15도로 설정
        self.stop_deg = 15         # 15도 이상 꺾이면 위험(정지)
        
        # === [속도 설정] ===
        self.max_speed = 3.0       # 직진 속도
        self.corner_speed = 1.5    # 코너 속도
        
        # === [라이다 설정] ===
        self.obstacle_dist = 0.6
        self.front_min_dist = 99.9
        
        self.get_logger().info(f"Controller Started. Limits: +/-{self.straight_deg}deg (Straight), +/-{self.stop_deg}deg (Stop)")

    def on_lidar_data(self, msg):
        ranges = msg.ranges
        if len(ranges) > 0:
            left = ranges[0:30]
            right = ranges[-30:]
            valid = [r for r in (left+right) if 0.05 < r < 10.0]
            if valid: self.front_min_dist = min(valid)
            else: self.front_min_dist = 99.9

    def on_lane_data(self, msg):
        if len(msg.data) < 2: return
        
        valid = bool(msg.data[0])
        angle_rad = msg.data[1]

        # === [핵심 변환] Radian(소수) -> Degree(정수) ===
        # 예: 0.1 rad -> 5.72도 -> 5 (int)
        current_deg = int(math.degrees(angle_rad))
        current_abs_deg = abs(current_deg)

        steer_cmd_int = 0
        drive_cmd_float = 0.0

        # 1. 장애물 감지 (최우선)
        if self.front_min_dist < self.obstacle_dist:
            drive_cmd_float = 0.0
            steer_cmd_int = current_deg # 핸들은 유지
            self.get_logger().warn(f"OBSTACLE STOP! Dist: {self.front_min_dist:.2f}")

        # 2. 주행 로직 (Degree 기준 판단)
        elif valid:
            steer_cmd_int = current_deg
            
            # (1) 급커브 위험 (15도 이상) -> 정지
            if current_abs_deg >= self.stop_deg:
                drive_cmd_float = 0.0
                # self.get_logger().info(f"Sharp Corner! {current_deg} deg")
                
            # (2) 직진 구간 (4도 이내) -> 고속
            elif current_abs_deg <= self.straight_deg:
                drive_cmd_float = self.max_speed
                
            # (3) 완만한 코너 (4도 ~ 15도) -> 감속
            else:
                drive_cmd_float = self.corner_speed
                
        else:
            # 차선 안 보임 -> 정지
            steer_cmd_int = 0
            drive_cmd_float = 0.0

        # === [최종 전송] ===
        self.pub_steer.publish(Int32(data=steer_cmd_int))      # Int32 전송
        self.pub_drive.publish(Float32(data=drive_cmd_float))  # Float32 전송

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