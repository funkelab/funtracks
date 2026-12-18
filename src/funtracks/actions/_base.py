from __future__ import annotations

import functools
import inspect
from typing import TYPE_CHECKING, Any, Self

from typing_extensions import override

from .serialization import decode_value, encode_value

if TYPE_CHECKING:
    from funtracks.data_model import Tracks


class Action:
    """Base class for all actions that can be applied to Tracks.

    Two types of actions exist:
    - BasicAction: Atomic operations that directly modify tracks and trigger annotations
    - ActionGroup: Composite operations that contain and execute BasicActions
    """

    def __init__(self, tracks: Tracks):
        """A modular change that can be applied to the given Tracks. The tracks must
        be passed in at construction time so that metadata needed to invert the action
        can be extracted.
        The change should be applied in the init function.

        Args:
            tracks (Tracks): The tracks that this action will edit
        """
        self.tracks = tracks

    def inverse(self) -> Action:
        """Get the inverse of this action. Calling this function does undo the action,
        since the change is applied in the action constructor.

        Raises:
            NotImplementedError: if the inverse is not implemented in the subclass

        Returns:
            Action: An action that un-does this action, bringing the tracks
                back to the exact state it had before applying this action.
        """
        raise NotImplementedError("Inverse not implemented")


class BasicAction(Action):
    """Atomic action that directly modifies tracks and triggers annotation updates.

    BasicActions are the primitive operations that annotators listen to and respond to.
    Examples: AddNode, DeleteEdge, UpdateNodeSeg, etc.
    """

    def to_dict(self) -> dict[str, Any]:
        """The action as a JSON-ready dict for the history log.

        The dict holds the class name under ``"a"`` and the constructor arguments
        needed to apply the action again with ``from_dict``. Each argument is read
        from the attribute of the same name, so an action that stores its arguments
        that way needs no code of its own.
        """
        # The constructor arguments, without self and tracks
        names = list(inspect.signature(type(self).__init__).parameters)[2:]
        arguments = {name: encode_value(getattr(self, name)) for name in names}
        return {"a": type(self).__name__, **arguments}

    @classmethod
    def from_dict(cls, tracks: Tracks, d: dict[str, Any]) -> Self:
        """Apply the action described by a dict from ``to_dict`` to the tracks."""
        arguments = {key: decode_value(value) for key, value in d.items() if key != "a"}
        return cls(tracks, **arguments)


class ActionGroup(Action):
    """Composite action that contains and executes multiple Actions.

    ActionGroups are high-level operations that encapsulate application logic.
    They can contain BasicActions or other ActionGroups.
    They are not passed to annotators - only the BasicActions they contain are.
    Examples: UserAddNode, UserDeleteEdge, etc.

    Subclasses apply their actions in ``__init__``. If that ``__init__`` raises, the
    actions applied so far are undone, newest first, so a failing group leaves no
    change outside the undo history. Like undo, this restores the solution, but
    elements the group added stay in ``graph_full`` as soft-deleted candidates.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # An inherited __init__ is already wrapped on the parent
        if "__init__" not in cls.__dict__:
            return
        init = cls.__init__

        @functools.wraps(init)
        def init_or_roll_back(self: ActionGroup, *args: Any, **kwargs: Any) -> None:
            try:
                init(self, *args, **kwargs)
            except Exception:
                # Skip if already in the undo history (e.g. a refresh listener raised).
                # tracks/actions are unset if the error came before super().__init__.
                undo_stack = (
                    self.tracks.action_history.undo_stack
                    if hasattr(self, "tracks")
                    else []
                )
                if not (undo_stack and undo_stack[-1] is self):
                    # Undo what was applied before the error, newest first
                    for action in reversed(getattr(self, "actions", [])):
                        action.inverse()
                raise

        cls.__init__ = init_or_roll_back  # type: ignore[method-assign]

    def __init__(
        self,
        tracks: Tracks,
        actions: list[Action],
    ):
        """A group of actions that is also an action.

        This is useful for creating composite actions from atomic BasicActions or other
        ActionGroups. Composite actions can contain application logic and can be un-done
        as a group.

        Args:
            tracks (Tracks): The tracks that this action will edit
            actions (list[Action]): A list of actions contained within the group, in the
                order in which they should be executed. Can be BasicActions or
                ActionGroups.
        """
        super().__init__(tracks)
        self.actions = actions

    @override
    def inverse(self) -> ActionGroup:
        actions = [action.inverse() for action in self.actions[::-1]]
        return ActionGroup(self.tracks, actions)
