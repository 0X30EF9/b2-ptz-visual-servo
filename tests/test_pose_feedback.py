"""Motion gates and frame conversions through the ROS pose callbacks, without DDS."""

import math
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from ptz_visual_servo.adapters.ros_generic import RosTopicPoseProvider


def pose_message(stamp=10, frame="odom", x=0.0, rotation=(0, 0, 0, 1)):
    return NS(
        header=NS(frame_id=frame, stamp=NS(sec=stamp, nanosec=0)),
        pose=NS(position=NS(x=x, y=0.0, z=0.0), orientation=NS(**dict(zip("xyzw", rotation)))),
    )


def odometry(stamp=10, linear=(0, 0, 0), angular=(0, 0, 0), **pose_args):
    msg = pose_message(stamp=stamp, **pose_args)
    twist = NS(linear=NS(**dict(zip("xyz", linear))), angular=NS(**dict(zip("xyz", angular))))
    return NS(header=msg.header, pose=NS(pose=msg.pose), twist=NS(twist=twist))


class TestPoseFeedback(unittest.TestCase):
    def setUp(self):
        self.buffer = Mock()
        self.runtime = Mock()
        self.clock = self.runtime.node.get_clock.return_value
        self.clock.now.return_value.nanoseconds = 10_000_000_000
        modules = {
            "geometry_msgs.msg": NS(PoseStamped=object, PoseWithCovarianceStamped=object),
            "nav_msgs.msg": NS(Odometry=object),
            "tf2_ros": NS(Buffer=lambda: self.buffer, TransformListener=Mock(), TransformException=LookupError),
            "rclpy.duration": NS(Duration=NS),
            "rclpy.time": NS(Time=NS),
        }
        mock_modules = patch.dict(sys.modules, modules)
        mock_modules.start()
        self.addCleanup(mock_modules.stop)
        mock_qos = patch("ptz_visual_servo.adapters.ros_generic.make_qos")
        mock_qos.start()
        self.addCleanup(mock_qos.stop)

    def provider(self, **cfg):
        return RosTopicPoseProvider(self.runtime, cfg)

    def test_pose_only_requires_consecutive_stamps_and_detects_rotation(self):
        p = self.provider(pose_msg_type="pose_stamped")
        p._on_pose_stamped(pose_message(8))
        self.assertFalse(p.get_snapshot().is_idle)
        with self.assertRaisesRegex(RuntimeError, "Motion unknown"):
            p.assert_idle(0)
        p._on_pose_stamped(pose_message(8))
        self.assertFalse(p.get_snapshot().is_idle)
        roll = (math.sin(0.25), 0, 0, math.cos(0.25))
        p._on_pose_stamped(pose_message(9, rotation=roll))
        self.assertAlmostEqual(p.get_snapshot().speed_max, 0.5)
        with self.assertRaisesRegex(RuntimeError, "moving"):
            p.assert_idle(0)
        # Negating a quaternion leaves its orientation unchanged.
        p._on_pose_stamped(pose_message(10, rotation=tuple(-v for v in roll)))
        self.assertTrue(p.assert_idle(0).is_idle)

    def test_pose_covariance_translation_frame_change_and_long_gap(self):
        p = self.provider(pose_msg_type="pose_with_covariance")
        p._on_pose_cov(odometry(9))
        p._on_pose_cov(odometry(10, x=0.5))
        self.assertAlmostEqual(p.get_snapshot().speed_max, 0.5)
        self.clock.now.return_value.nanoseconds = 11_000_000_000
        p._on_pose_cov(odometry(11, frame="map", x=0.5))
        self.assertFalse(p.get_snapshot().is_idle)
        self.clock.now.return_value.nanoseconds = 20_000_000_000
        p._on_pose_cov(odometry(20, frame="map", x=0.5))
        self.assertFalse(p.get_snapshot().is_idle)

    def test_odometry_checks_all_axes_and_fresh_source_stamp(self):
        p = self.provider()
        for kwargs in ({"linear": (0, 0, 0.2)}, {"angular": (0.04, 0.04, 0)}, {"angular": (0, 0, math.nan)}):
            p._on_odom(odometry(**kwargs))
            self.assertFalse(p.get_snapshot().is_idle)
            with self.assertRaises(RuntimeError):
                p.assert_idle(0)
        for stamp in (0, 1, 11):
            p._on_odom(odometry(stamp))
            with self.assertRaisesRegex(RuntimeError, "No fresh"):
                p.assert_idle(0)
        p._on_odom(odometry())
        self.assertEqual(p.assert_idle(0).frame_id, "odom")
        self.buffer.lookup_transform.assert_not_called()

    def test_goal_and_pose_share_map_at_odometry_stamp(self):
        p = self.provider(goal_topic="/goal_pose")
        p._on_goal(pose_message(2, frame="map", x=3.0))
        p._on_odom(odometry(x=1.0))
        self.buffer.lookup_transform.return_value.transform = NS(
            translation=NS(x=3, y=0, z=0),
            rotation=NS(x=0, y=0, z=math.sin(math.pi / 4), w=math.cos(math.pi / 4)),
        )
        s = p.assert_idle(0)
        self.assertEqual(s.frame_id, "map")
        self.assertEqual(s.meta["source_frame"], "odom")
        self.assertAlmostEqual(s.pose.x, 3)
        self.assertAlmostEqual(s.pose.y, 1)
        self.assertAlmostEqual(s.pose.rpy_deg()[2], 90.0)
        self.assertEqual(s.nav_target.x, 3)
        target, source, stamp = self.buffer.lookup_transform.call_args.args
        self.assertEqual((target, source, stamp.nanoseconds), ("map", "odom", 10_000_000_000))

    def test_missing_tf_fails_and_same_frame_requires_no_tf(self):
        p = self.provider(goal_topic="/goal_pose")
        self.buffer.lookup_transform.side_effect = LookupError("no connection")
        p._on_odom(odometry())
        p._on_goal(pose_message(8, frame="map"))
        with self.assertRaisesRegex(RuntimeError, "TF odom -> map unavailable"):
            p.get_snapshot(0)
        p._on_goal(pose_message(8, frame="odom"))
        self.assertEqual(p.get_snapshot().frame_id, "odom")
        self.buffer.lookup_transform.assert_called_once()
        p._on_goal(pose_message(frame=""))
        with self.assertRaisesRegex(RuntimeError, "empty frame_id"):
            p.get_snapshot(0)

    def test_fixed_reference_transforms_persistent_goal_once_at_its_stamp(self):
        p = self.provider(goal_topic="/goal_pose", reference_frame="map")
        p._on_odom(odometry(frame="map"))
        self.buffer.lookup_transform.return_value.transform = NS(
            translation=NS(x=2.0, y=0, z=0), rotation=NS(x=0, y=0, z=0, w=1),
        )
        for stamp, expected in ((4, 4), (0, 10)):
            p._on_goal(pose_message(stamp, frame="odom", x=1))
            self.assertEqual(p.assert_idle(0).nav_target.x, 3.0)
            self.assertEqual(p.assert_idle(0).nav_target.x, 3.0)
            self.assertEqual(self.buffer.lookup_transform.call_args.args[2].nanoseconds, expected * 10**9)
            self.buffer.lookup_transform.assert_called_once()
            self.buffer.lookup_transform.reset_mock()

    def test_rechecks_motion_and_goal_while_tf_waits(self):
        p = self.provider(goal_topic="/goal_pose")
        fixed_goal = pose_message(6, frame="map")
        transform = NS(transform=NS(
            translation=NS(x=0, y=0, z=0), rotation=NS(x=0, y=0, z=0, w=1),
        ))

        def lookup_during(update):
            p._on_goal(fixed_goal)
            p._on_odom(odometry(8))
            def lookup(*args, **kwargs):
                update()
                return transform
            self.buffer.lookup_transform.side_effect = lookup
            return p.assert_idle(0)

        # A new stationary pose or a repeated map-frame goal is harmless.
        self.assertTrue(lookup_during(lambda: p._on_odom(odometry(9))).is_idle)
        self.assertTrue(lookup_during(lambda: p._on_goal(pose_message(7, frame="map"))).is_idle)
        def move_then_stop():
            p._on_odom(odometry(9, angular=(0, 0.3, 0)))
            p._on_odom(odometry(10))
        with self.assertRaisesRegex(RuntimeError, "motion changed"):
            lookup_during(move_then_stop)
        with self.assertRaisesRegex(RuntimeError, "goal changed"):
            lookup_during(lambda: p._on_goal(pose_message(7, frame="map", x=1)))
        with self.assertRaisesRegex(RuntimeError, "changed frame"):
            lookup_during(lambda: p._on_odom(odometry(9, frame="other_odom")))
