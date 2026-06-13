import ast
import math
import re


_POINT_RE = re.compile(r"\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)")


def _as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def json_safe(value):
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def _to_points(value):
    if value is None:
        return []

    if hasattr(value, "tolist"):
        value = value.tolist()

    if isinstance(value, str):
        return extract_points_from_text(value)

    points = []
    for point in value:
        if hasattr(point, "tolist"):
            point = point.tolist()
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            points.append((_as_float(point[0]), _as_float(point[1])))
    return points


def extract_points_from_text(text):
    if not text:
        return []

    matches = _POINT_RE.findall(text)
    return [(_as_float(x), _as_float(y)) for x, y in matches]


def extract_trajectory_from_text(text):
    if not text:
        return []

    marker_patterns = (
        r"planned trajectory.*?:\s*(\[[^\]]*\])",
        r"future waypoint coordinates in 3s:\s*(\[[^\]]*\])",
    )
    for pattern in marker_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if not match:
            continue
        try:
            parsed = ast.literal_eval(match.group(1))
            points = _to_points(parsed)
            if points:
                return points
        except (SyntaxError, ValueError):
            points = extract_points_from_text(match.group(1))
            if points:
                return points

    return extract_points_from_text(text)


def extract_speed_from_ego_text(text):
    if not text:
        return 0.0

    vel_match = re.search(
        r"Velocity\s*\(vx,vy\):\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)",
        text,
    )
    if vel_match:
        vx = _as_float(vel_match.group(1))
        vy = _as_float(vel_match.group(2))
        return math.hypot(vx, vy)

    heading_match = re.search(r"Heading Speed:\s*\(([-+]?\d*\.?\d+)\)", text)
    if heading_match:
        return abs(_as_float(heading_match.group(1)))

    return 0.0


def has_stop_signal(text):
    if not text:
        return False
    return bool(re.search(r"\b(stop sign|red light|red traffic light)\b", text, re.IGNORECASE))


def has_stop_intent(text):
    if not text:
        return False

    plan_matches = re.findall(
        r"(?:Driving\s*Plan|Meta\s*Action)\s*:\s*([^\n\r]*)",
        text,
        re.IGNORECASE,
    )
    for plan in plan_matches:
        if re.search(
            r"\b(SUDDEN\s+STOP|STOP|BRAKE|HARD\s+BRAKE|DECELERATE|SLOW\s+DOWN)\b",
            plan,
            re.IGNORECASE,
        ):
            return True

    return bool(re.search(r"\b(SUDDEN\s+STOP|EMERGENCY\s+BRAK(?:E|ING))\b", text, re.IGNORECASE))


def extract_front_object_distance(perception_text, lateral_limit=2.8):
    if not perception_text:
        return float("inf")

    object_pattern = re.compile(
        r"(?:Front object detected,\s*)?object type:\s*([a-zA-Z_]+),\s*"
        r"object id:\s*([-\d]+),\s*position:\s*"
        r"\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)",
        re.IGNORECASE,
    )

    best = float("inf")
    for _, _, x_raw, y_raw in object_pattern.findall(perception_text):
        x = _as_float(x_raw)
        y = _as_float(y_raw)
        if y >= 0.0 and abs(x) <= lateral_limit:
            best = min(best, math.hypot(x, y))

    return best


def trajectory_metrics(points, dt=0.5):
    if len(points) < 2:
        return {
            "num_points": len(points),
            "path_length": 0.0,
            "forward_progress": 0.0,
            "final_speed": 0.0,
            "max_backtrack": 0.0,
            "stop_like": False,
        }

    path_length = 0.0
    max_backtrack = 0.0
    for idx in range(len(points) - 1):
        dx = points[idx + 1][0] - points[idx][0]
        dy = points[idx + 1][1] - points[idx][1]
        path_length += math.hypot(dx, dy)
        max_backtrack = max(max_backtrack, points[idx][1] - points[idx + 1][1])

    last_dx = points[-1][0] - points[-2][0]
    last_dy = points[-1][1] - points[-2][1]
    final_speed = math.hypot(last_dx, last_dy) / dt if dt > 0 else 0.0
    forward_progress = points[-1][1] - points[0][1]
    stop_like = path_length <= 3.0 or points[-1][1] <= 3.0 or final_speed <= 0.5

    return {
        "num_points": len(points),
        "path_length": path_length,
        "forward_progress": forward_progress,
        "final_speed": final_speed,
        "max_backtrack": max_backtrack,
        "stop_like": stop_like,
    }


def object_continuity_violations(text, dt=0.5):
    if not text:
        return []

    traj_pattern = re.compile(
        r"Object type:\s*([a-zA-Z_]+),\s*object id:\s*([-\d]+),\s*"
        r"future waypoint coordinates in 3s:\s*(\[[^\]]*\])",
        re.IGNORECASE | re.DOTALL,
    )
    violations = []
    for object_type, object_id, traj_text in traj_pattern.findall(text):
        points = extract_points_from_text(traj_text)
        if len(points) < 2:
            continue
        limit = 5.0 if "pedestrian" in object_type.lower() else 40.0
        for idx in range(len(points) - 1):
            speed = math.hypot(
                points[idx + 1][0] - points[idx][0],
                points[idx + 1][1] - points[idx][1],
            ) / dt
            if speed > limit:
                violations.append(
                    {
                        "object_type": object_type.lower(),
                        "object_id": object_id,
                        "step": idx,
                        "speed": speed,
                        "limit": limit,
                    }
                )
    return violations


class KinematicGuidedSNCD:
    """Training-free physics checks for retrieved driving memories."""

    def __init__(
        self,
        a_max=8.0,
        safe_ttc=15.0,
        min_stop_dist=50.0,
        min_ego_speed=1.0,
        stop_progress_threshold=3.0,
        degenerate_path_threshold=1.5,
        degenerate_progress_threshold=0.5,
        degenerate_backtrack_threshold=0.2,
        backtrack_threshold=0.5,
        block_unjustified_stop=False,
        enable_kinematic_limit=True,
        enable_scene_causality=True,
        enable_stop_like=True,
        enable_stop_intent=True,
        enable_degenerate_stop=True,
        enable_backtrack=True,
        enable_object_continuity=True,
        dt=0.5,
        horizon=3.0,
    ):
        self.a_max = float(a_max)
        self.safe_ttc = float(safe_ttc)
        self.min_stop_dist = float(min_stop_dist)
        self.min_ego_speed = float(min_ego_speed)
        self.stop_progress_threshold = float(stop_progress_threshold)
        self.degenerate_path_threshold = float(degenerate_path_threshold)
        self.degenerate_progress_threshold = float(degenerate_progress_threshold)
        self.degenerate_backtrack_threshold = float(degenerate_backtrack_threshold)
        self.backtrack_threshold = float(backtrack_threshold)
        self.block_unjustified_stop = bool(block_unjustified_stop)
        self.enable_kinematic_limit = bool(enable_kinematic_limit)
        self.enable_scene_causality = bool(enable_scene_causality)
        self.enable_stop_like = bool(enable_stop_like)
        self.enable_stop_intent = bool(enable_stop_intent)
        self.enable_degenerate_stop = bool(enable_degenerate_stop)
        self.enable_backtrack = bool(enable_backtrack)
        self.enable_object_continuity = bool(enable_object_continuity)
        self.dt = float(dt)
        self.horizon = float(horizon)

    def _extract_scene_points(self, scene, memory_text=None):
        if isinstance(scene, dict):
            for key in ("ego_fut_traj", "trajectory", "planned_trajectory"):
                points = _to_points(scene.get(key))
                if points:
                    return points

        return extract_trajectory_from_text(memory_text or "")

    def _current_context(self, working_memory):
        working_memory = working_memory or {}
        ego_text = working_memory.get("ego_prompts") or working_memory.get("ego") or ""
        perception_text = (
            working_memory.get("perception_prompts")
            or working_memory.get("perception")
            or ""
        )
        current_text = ego_text + "\n" + perception_text
        v_ego = extract_speed_from_ego_text(ego_text)
        d_front = extract_front_object_distance(perception_text)
        ttc = d_front / v_ego if v_ego > 1e-3 else float("inf")
        return {
            "ego_text": ego_text,
            "perception_text": perception_text,
            "v_ego": v_ego,
            "d_front": d_front,
            "ttc": ttc,
            "has_stop_signal": has_stop_signal(current_text),
        }

    def _scene_text(self, scene, memory_text=None):
        pieces = [memory_text or ""]
        if isinstance(scene, dict):
            for key in ("ego", "perception", "reasoning", "chain_of_thoughts", "document_text"):
                value = scene.get(key)
                if isinstance(value, str):
                    pieces.append(value)
        return "\n".join(piece for piece in pieces if piece)

    def score(self, scene, working_memory=None, memory_text=None):
        reasons = []
        warnings = []
        details = {}

        points = self._extract_scene_points(scene, memory_text=memory_text)
        metrics = trajectory_metrics(points, dt=self.dt)
        current = self._current_context(working_memory)
        scene_text = self._scene_text(scene, memory_text=memory_text)

        details.update(current)
        details["trajectory_metrics"] = metrics

        if self.enable_kinematic_limit and len(points) >= 2:
            a_req = abs(current["v_ego"] - metrics["final_speed"]) / self.horizon
            details["a_req"] = a_req
            if a_req > self.a_max:
                reasons.append("kinematic_limit_exceeded")
        else:
            details["a_req"] = None

        safe_context = (
            not current["has_stop_signal"]
            and current["v_ego"] >= self.min_ego_speed
            and (
                current["d_front"] >= self.min_stop_dist
                or current["ttc"] >= self.safe_ttc
            )
        )
        stop_like = self.enable_stop_like and (
            metrics["stop_like"]
            or metrics["path_length"] <= self.stop_progress_threshold
        )
        stop_intent = self.enable_stop_intent and has_stop_intent(scene_text)
        details["safe_context"] = safe_context
        details["stop_like"] = stop_like
        details["stop_intent"] = stop_intent
        details["enabled_filters"] = {
            "kinematic_limit": self.enable_kinematic_limit,
            "scene_causality": self.enable_scene_causality,
            "stop_like": self.enable_stop_like,
            "stop_intent": self.enable_stop_intent,
            "degenerate_stop": self.enable_degenerate_stop,
            "backtrack": self.enable_backtrack,
            "object_continuity": self.enable_object_continuity,
        }
        unjustified_stop = self.enable_scene_causality and (stop_like or stop_intent) and safe_context
        if unjustified_stop:
            warning_name = (
                "stop_intent_without_current_hazard"
                if stop_intent and not stop_like
                else "stop_like_memory_without_current_hazard"
            )
            warnings.append(warning_name)
            if self.block_unjustified_stop:
                reasons.append(warning_name)

        degenerate_stop = (
            stop_like
            and metrics["path_length"] <= self.degenerate_path_threshold
            and metrics["forward_progress"] <= self.degenerate_progress_threshold
            and metrics["max_backtrack"] >= self.degenerate_backtrack_threshold
        )
        if self.enable_degenerate_stop and degenerate_stop:
            reasons.append("degenerate_stop_trajectory")

        if self.enable_backtrack and metrics["max_backtrack"] > self.backtrack_threshold:
            reasons.append("retrieved_trajectory_backtracks")

        continuity_violations = (
            object_continuity_violations(scene_text)
            if self.enable_object_continuity
            else []
        )
        details["object_continuity_violations"] = continuity_violations
        details["warnings"] = warnings
        if continuity_violations:
            reasons.append("object_spatiotemporal_inconsistency")

        return bool(reasons), reasons, details
