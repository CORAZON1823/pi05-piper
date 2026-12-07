"""Piper ROS observation/command interface; no ACT model or training dependency."""

import threading
import time

import numpy as np

SENSOR_TOPICS = [
    "/camera_f/color/image_raw",
    "/camera_l/color/image_raw",
    "/camera_r/color/image_raw",
    "/puppet/joint_left",
    "/puppet/joint_right",
]
CMD_TOPICS = ["/master/joint_left", "/master/joint_right"]


class LiveSensors:
    def __init__(self, *, extra_checks=True):
        from cv_bridge import CvBridge
        import rospy
        from sensor_msgs.msg import Image
        from sensor_msgs.msg import JointState

        self.rospy, self.JointState, self.bridge = rospy, JointState, CvBridge()
        self.lock, self.messages, self.publishers = threading.Lock(), {}, None
        self.extra_checks = extra_checks
        self.last_image_stamp = -1.0
        rospy.init_node("pi05_piper_bridge", anonymous=True, disable_signals=True)
        self.subscribers = [
            rospy.Subscriber(
                t,
                Image if i < 3 else JointState,
                self.callback,
                callback_args=t,
                queue_size=1,
                buff_size=4 * 1024 * 1024,
                tcp_nodelay=True,
            )
            for i, t in enumerate(SENSOR_TOPICS)
        ]

    def callback(self, msg, topic):
        with self.lock:
            self.messages[topic] = (msg, time.monotonic())

    def snapshot(self, timeout=5.0):
        deadline = None if timeout is None else time.monotonic() + timeout
        while (deadline is None or time.monotonic() < deadline) and not self.rospy.is_shutdown():
            with self.lock:
                entries = [self.messages.get(t) for t in SENSOR_TOPICS]
            if all(e is not None for e in entries):
                msgs = [e[0] for e in entries]
                stamps = np.array([m.header.stamp.to_sec() for m in msgs])
                image_stamp = min(stamps[:3])
                recent = all(time.monotonic() - e[1] < 0.5 for e in entries)
                age = self.rospy.Time.now().to_sec() - stamps
                timing_ok = (
                    recent and np.all(stamps > 0) and np.all(age < 0.5) and np.all(age > -0.1) and np.ptp(stamps) < 0.15
                )
                if (not self.extra_checks or timing_ok) and image_stamp > self.last_image_stamp:
                    images = []
                    for m in msgs[:3]:
                        if (m.height, m.width, m.encoding) != (480, 640, "rgb8"):
                            raise ValueError("Expected 640x480 rgb8 images, matching training")
                        images.append(self.bridge.imgmsg_to_cv2(m, "rgb8"))
                    if any(len(m.position) != 7 for m in msgs[3:]):
                        raise ValueError("Expected seven position values per arm")
                    q = np.concatenate([m.position for m in msgs[3:]])
                    if not np.isfinite(q).all():
                        raise ValueError("Invalid arm feedback")
                    self.last_image_stamp = image_stamp
                    return images, q, stamps
            time.sleep(0.005)
        raise RuntimeError("Camera/arm feedback missing, stale, or unsynchronized; stopped publishing")

    def check_control_ownership(self):
        import rosgraph

        pubs, subs, _ = rosgraph.Master(self.rospy.get_name()).getSystemState()
        pub_map, sub_map = dict(pubs), dict(subs)
        for topic in CMD_TOPICS:
            others = [n for n in pub_map.get(topic, []) if n != self.rospy.get_name()]
            if others:
                raise RuntimeError(
                    f"{topic} already has other publishers: {others}. Stop teleop feedback/control node first."
                )
            control_nodes = [n for n in sub_map.get(topic, []) if self.rospy.get_param(n + "/mode", None) == 1]
            if len(control_nodes) != 1:
                raise RuntimeError(f"{topic}: expected exactly one mode:=1 arm control subscriber")

    def enable_publishing(self):
        if self.extra_checks:
            self.check_control_ownership()
        self.publishers = [self.rospy.Publisher(t, self.JointState, queue_size=1, tcp_nodelay=True) for t in CMD_TOPICS]
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if all(p.get_num_connections() for p in self.publishers):
                return
            time.sleep(0.02)
        raise RuntimeError("Control publishers did not connect")

    def publish(self, q):
        for i, pub in enumerate(self.publishers):
            msg = self.JointState()
            msg.header.stamp = self.rospy.Time.now()
            msg.name = [f"joint{j}" for j in range(7)]
            msg.position = q[i * 7 : (i + 1) * 7].tolist()
            pub.publish(msg)
