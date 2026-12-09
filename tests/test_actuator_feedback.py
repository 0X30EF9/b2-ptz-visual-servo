"""Actuator feedback and unit conversion contracts without a ROS graph or hardware."""

import importlib
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ptz_visual_servo.adapters.ros_generic import RosTopicPtzActuator


class FakeTwist:
    def __init__(self):
        self.angular = SimpleNamespace(y=0.0, z=0.0)


def make_topic_actuator(**config):
    runtime = Mock()
    runtime.node.get_clock.return_value.now.return_value = SimpleNamespace(nanoseconds=0)
    fake_msgs = {
        "geometry_msgs.msg": SimpleNamespace(Twist=FakeTwist, Vector3=SimpleNamespace, Vector3Stamped=SimpleNamespace),
        "sensor_msgs.msg": SimpleNamespace(JointState=SimpleNamespace),
        "std_msgs.msg": SimpleNamespace(Float64MultiArray=SimpleNamespace),
    }
    defaults = {"settle_after_move_sec": 0, "settle_after_zoom_sec": 0, "move_timeout_sec": 0.1}
    with patch.dict("sys.modules", fake_msgs), patch("ptz_visual_servo.adapters.ros_generic.make_qos"):
        return RosTopicPtzActuator(runtime, {**defaults, **config})


def make_header(stamp_ns):
    sec, nanosec = divmod(stamp_ns, 1_000_000_000)
    return SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec))


def joint_feedback(actuator, pan, zoom=1.0, stamp_ns=None):
    actuator._on_joint_state(SimpleNamespace(
        name=[actuator.pan_joint, actuator.tilt_joint, actuator.zoom_joint],
        position=[pan, 0.0, zoom],
        header=make_header(stamp_ns) if stamp_ns is not None else None,
    ))


class TestRosActuatorFeedback(unittest.TestCase):
    def test_joint_state_round_trip(self):
        for config, ninety in (({}, math.pi / 2), ({"angle_unit": "deg"}, 90.0)):
            with self.subTest(config=config):
                actuator = make_topic_actuator(**config)
                joint_feedback(actuator, 0.0)
                actuator._pub.publish.side_effect = actuator._on_joint_state
                state = actuator.move_to_position(90, 0)
                cmd = actuator._pub.publish.call_args.args[0]
                self.assertAlmostEqual(cmd.position[0], ninety)
                self.assertAlmostEqual(state.pan, 90.0)

    def test_position_fresh_feedback_confirms_wrong_angle_or_zoom_times_out(self):
        for pan, zoom in ((0, 2), (math.pi / 2, 1)):
            actuator = make_topic_actuator(move_timeout_sec=0.01)
            joint_feedback(actuator, 0)
            actuator._pub.publish.side_effect = lambda _: joint_feedback(actuator, pan, zoom)
            with self.subTest(pan=pan, zoom=zoom), self.assertRaisesRegex(TimeoutError, "timed out"):
                actuator.move_to_position(90, 0, zoom=2)

    def test_position_feedback_must_postdate_command(self):
        actuator = make_topic_actuator(move_timeout_sec=0.01)
        joint_feedback(actuator, math.pi / 2)
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            actuator.move_to_position(90, 0)

    def test_stamped_position_uses_measurement_time_for_acknowledgement(self):
        for state_type in ("joint_state", "vector3_stamped"):
            for stamp_ns, succeeds in ((9_900_000_000, False), (10_000_000_000, False), (10_100_000_000, True)):
                with self.subTest(state_type=state_type, stamp_ns=stamp_ns):
                    actuator = make_topic_actuator(state_msg_type=state_type, move_timeout_sec=0.03)
                    clock = actuator.runtime.node.get_clock().now()
                    clock.nanoseconds = 10_000_000_000

                    def send(pan_deg, measured_ns):
                        if state_type == "joint_state":
                            joint_feedback(actuator, math.radians(pan_deg), stamp_ns=measured_ns)
                        else:
                            actuator._on_vec3_stamped(SimpleNamespace(
                                header=make_header(measured_ns), vector=SimpleNamespace(x=pan_deg, y=0, z=1),
                            ))

                    send(0, 9_800_000_000)

                    def on_command(_msg):
                        clock.nanoseconds = 10_100_000_000
                        send(90, stamp_ns)

                    actuator._pub.publish.side_effect = on_command
                    if succeeds:
                        self.assertAlmostEqual(actuator.move_to_position(90, 0).pan, 90)
                    else:
                        with self.assertRaisesRegex(TimeoutError, "timed out"):
                            actuator.move_to_position(90, 0)

    def test_stamped_age_and_duplicates_during_paused_clock(self):
        actuator = make_topic_actuator(state_max_age_sec=1)
        clock = actuator.runtime.node.get_clock().now()
        clock.nanoseconds = 10_000_000_000
        joint_feedback(actuator, 0, stamp_ns=8_000_000_000)
        with self.assertRaisesRegex(TimeoutError, "timestamp"):
            actuator.get_position()
        with patch("ptz_visual_servo.adapters.ros_generic.time.monotonic") as wall:
            wall.return_value = 100.0
            joint_feedback(actuator, 0, stamp_ns=10_000_000_000)
            joint_feedback(actuator, math.pi / 2, stamp_ns=9_900_000_000)
            self.assertEqual(actuator.get_position().pan, 0)
            wall.return_value = 102.0
            joint_feedback(actuator, 0, stamp_ns=10_000_000_000)
            with self.assertRaisesRegex(TimeoutError, "Stale PTZ feedback"):
                actuator.get_position()

    def test_zero_stamp_uses_arrival_even_with_stopped_ros_clock(self):
        actuator = make_topic_actuator()
        joint_feedback(actuator, 0, stamp_ns=0)
        actuator._pub.publish.side_effect = lambda _: joint_feedback(actuator, math.pi / 2, stamp_ns=0)
        self.assertAlmostEqual(actuator.move_to_position(90, 0).pan, 90)

        actuator = make_topic_actuator(state_msg_type="vector3", cmd_msg_type="vector3")
        actuator._on_vec3(SimpleNamespace(x=0, y=0, z=1))
        actuator._pub.publish.side_effect = actuator._on_vec3
        self.assertAlmostEqual(actuator.move_to_position(90, 0).pan, 90)

    def test_twist_rejects_delayed_pre_motion_target_feedback(self):
        actuator = make_topic_actuator(cmd_msg_type="twist", move_timeout_sec=0.2)
        actuator.runtime.node.get_clock().now().nanoseconds = 10_000_000_000
        joint_feedback(actuator, 0, stamp_ns=9_800_000_000)
        actuator._pub.publish.side_effect = lambda _: joint_feedback(actuator, math.pi / 2, stamp_ns=9_900_000_000)
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            actuator.move_to_position(90, 0)
        sent = [call.args[0].angular.z for call in actuator._pub.publish.call_args_list]
        self.assertNotEqual(sent[0], 0)
        self.assertTrue(all(speed == 0 for speed in sent[1:]))

    def test_position_feedback_loss_during_move(self):
        actuator = make_topic_actuator(state_max_age_sec=0.01)
        joint_feedback(actuator, 0)
        with self.assertRaisesRegex(TimeoutError, "Stale PTZ feedback"):
            actuator.move_to_position(90, 0)
        with self.assertRaisesRegex(TimeoutError, "Stale PTZ feedback"):
            actuator.get_position()

    def test_nonfinite_samples_cannot_refresh_feedback(self):
        actuator = make_topic_actuator(state_max_age_sec=1.0)
        with patch("ptz_visual_servo.adapters.ros_generic.time.monotonic") as wall:
            wall.return_value = 100.0
            joint_feedback(actuator, math.pi / 2)
            wall.return_value = 100.8
            for field in ("x", "y", "z"):
                for value in (float("nan"), float("inf"), float("-inf")):
                    sample = SimpleNamespace(x=0, y=0, z=1)
                    setattr(sample, field, value)
                    actuator._on_vec3(sample)
                    self.assertAlmostEqual(actuator.get_position().pan, 90.0)
            wall.return_value = 101.2
            with self.assertRaisesRegex(TimeoutError, "Stale PTZ feedback"):
                actuator.get_position()

    def test_twist_stops_after_success_feedback_loss_and_timeout(self):
        for outcome in ("arrived", "stale", "timed out"):
            with self.subTest(outcome=outcome):
                actuator = make_topic_actuator(
                    cmd_msg_type="twist", state_max_age_sec=0.02 if outcome == "stale" else 2.0,
                    move_timeout_sec=0.02 if outcome == "timed out" else 1.0,
                )
                joint_feedback(actuator, 0)
                if outcome == "arrived":
                    actuator._pub.publish.side_effect = lambda _: joint_feedback(actuator, math.pi / 2)
                    self.assertAlmostEqual(actuator.move_to_position(90, 0, zoom=1).pan, 90)
                else:
                    with self.assertRaisesRegex(TimeoutError, "Stale" if outcome == "stale" else "timed out"):
                        actuator.move_to_position(90, 0)
                sent = [call.args[0].angular.z for call in actuator._pub.publish.call_args_list]
                self.assertNotEqual(sent[0], 0)
                self.assertEqual(sent[-1], 0)

    def test_twist_rejects_zoom_change_before_motion(self):
        actuator = make_topic_actuator(cmd_msg_type="twist")
        joint_feedback(actuator, 0)
        with self.assertRaisesRegex(ValueError, "cannot change zoom"):
            actuator.move_to_position(90, 0, zoom=5)
        actuator._pub.publish.assert_not_called()


class TestHikmicroActuatorFeedback(unittest.TestCase):
    def make_client(self):
        service = SimpleNamespace(Request=SimpleNamespace)
        fake_imports = {
            "rclpy": Mock(),
            "rclpy.signals": SimpleNamespace(SignalHandlerOptions=Mock()),
            "hikmicro_interfaces.srv": SimpleNamespace(
                GetImages=service, GetPtzPosition=service, MoveToPtzPosition=service, PointToImage=service,
            ),
        }
        with patch.dict("sys.modules", fake_imports):
            api = importlib.import_module("ptz_visual_servo.ptz_ros_client")
            client = api.PtzRosClient({"move_timeout_sec": 0.01})
        client._call = Mock(return_value=SimpleNamespace(success=True))
        return client, api.PtzState

    def test_hikmicro_raises_after_second_timeout(self):
        client, state = self.make_client()
        client.get_position = Mock(return_value=state(0, 0, 1))
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            client.move_to_position(90, 0, settle_sec=0)
        self.assertEqual(client._call.call_count, 2)

    def test_hikmicro_arrival(self):
        client, state = self.make_client()
        client.get_position = Mock(side_effect=[state(0, 0, 1), state(90, 0, 2), state(90, 0, 2)])
        self.assertEqual(client.move_to_position(90, 0, zoom=2, settle_sec=0), state(90, 0, 2))
        self.assertEqual(client._call.call_count, 1)
