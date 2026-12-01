"""Keyboard helm and four synchronized camera views for a live Isaac session."""

import numpy as np


_AXES = (("W", "S"), ("A", "D"), ("R", "F"), ("Q", "E"))
_DRIVE_KEYS = {key for pair in _AXES for key in pair}
_CAMERAS = (("camera_stereo_port", "Stereo port"), ("camera_stereo_starboard", "Stereo starboard"),
            ("camera_down", "Down"), ("camera_up", "Up"))


class PilotUI:
    """Read vehicle-relative pilot axes and present the latest synchronized images."""

    def __init__(self):
        import carb.eventdispatcher
        import carb.input
        import omni.ui as ui

        self._keys = set()
        self._requests = set()
        self._input = carb.input.acquire_input_interface()
        self._providers = {}
        self._rgba = {}
        self._window = ui.Window("R4 live pilot", width=420, height=420)
        self._window.deferred_dock_in("Property", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
        with self._window.frame:
            with ui.VStack(spacing=3):
                ui.Label("Click the stream, then hold a key to drive.", height=19)
                ui.Label("W / S   Forward / back      A / D   Strafe left / right", height=18)
                ui.Label("Q / E   Turn left / right      R / F   Up / down", height=18)
                with ui.HStack(height=25, spacing=3):
                    ui.Button("Brake (Space)", clicked_fn=lambda: self._request("brake"))
                    ui.Button("Reset (Home)", clicked_fn=lambda: self._request("reset"))
                    ui.Button("Frame R4", clicked_fn=lambda: self._request("frame"))
                self._status = ui.Label("Waiting for camera frames", height=20)
                for row in (_CAMERAS[:2], _CAMERAS[2:]):
                    with ui.HStack(spacing=4):
                        for name, label in row:
                            with ui.VStack():
                                ui.Label(label, height=17)
                                provider = ui.ByteImageProvider()
                                self._providers[name] = provider
                                ui.ImageWithProvider(provider, style={"fill_policy": ui.FillPolicy.PRESERVE_ASPECT_FIT})

        # Handle helm shortcuts before Kit sees Space as a timeline shortcut or
        # W/E/R as gizmo shortcuts. Input from WebRTC can use a virtual keyboard.
        self._subscription = self._input.subscribe_to_input_events(
            self._on_input, order=carb.input.SUBSCRIPTION_ORDER_FIRST
        )
        events = carb.eventdispatcher.get_eventdispatcher()
        self._focus_guards = [
            events.observe_event(order=0, event_name=name, on_event=self._on_focus_change)
            for name in ("omni.appwindow:window:focus", "omni.kit.livestream.client_disconnected")
        ]

    def _on_focus_change(self, _event):
        self.clear_input()

    def _request(self, action):
        if action in ("brake", "reset"):
            self.clear_input()
        self._requests.add(action)

    def _on_input(self, item):
        import carb.input as ci

        if item.deviceType != ci.DeviceType.KEYBOARD:
            return True
        event = item.event
        if event.type == ci.KeyboardEventType.CHAR:
            return True
        key = event.input.name
        if key not in _DRIVE_KEYS and key not in ("SPACE", "HOME"):
            return True
        # Always honor a release, even when Command/Alt was pressed mid-chord.
        if event.type == ci.KeyboardEventType.KEY_RELEASE:
            captured = key in self._keys or not self._shortcut_modifier(event, ci)
            self._keys.discard(key)
            return not captured
        if self._shortcut_modifier(event, ci):
            return True
        if event.type == ci.KeyboardEventType.KEY_PRESS:
            if key == "SPACE":
                self._request("brake")
            elif key == "HOME":
                self._request("reset")
            else:
                self._keys.add(key)
        return False

    @staticmethod
    def _shortcut_modifier(event, ci):
        return event.modifiers & (ci.KEYBOARD_MODIFIER_FLAG_CONTROL | ci.KEYBOARD_MODIFIER_FLAG_ALT |
                                  ci.KEYBOARD_MODIFIER_FLAG_SUPER)

    def axes(self):
        """Normalized forward, port, up and port yaw; opposing held keys cancel."""
        return tuple((positive in self._keys) - (negative in self._keys) for positive, negative in _AXES)

    def clear_input(self):
        self._keys.clear()

    def _take(self, action):
        if action not in self._requests:
            return False
        self._requests.remove(action)
        return True

    def take_brake(self):
        return self._take("brake")

    def take_reset(self):
        return self._take("reset")

    def take_frame(self):
        return self._take("frame")

    def set_status(self, text):
        self._status.text = text

    def update_frames(self, frames):
        for name, provider in self._providers.items():
            rgb = frames[name]
            height, width = rgb.shape[:2]
            rgba = self._rgba.get(name)
            if rgba is None or rgba.shape[:2] != (height, width):
                rgba = np.empty((height, width, 4), dtype=np.uint8)
                rgba[:, :, 3] = 255
                self._rgba[name] = rgba
            rgba[:, :, :3] = rgb
            provider.set_data_array(rgba, [width, height])

    def close(self):
        self._input.unsubscribe_to_input_events(self._subscription)
        self._focus_guards.clear()
        self.clear_input()
        self._window.destroy()
