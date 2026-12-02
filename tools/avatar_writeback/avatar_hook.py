"""Server-side adapter between a finalized avatar turn and B13 Open WebUI storage.

Integrate these two calls into your *avatar backend*:
    await hook.start_session()
    await hook.save_completed_exchange(...)

The avatar backend must provide an authenticated student's Open WebUI user ID
and student-scoped token. Never pass or expose the token in browser requests.

One hook instance per student + avatar session. This prototype keeps its chat ID
in memory; persist the avatar_session_id -> chat_id mapping before production.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from .writer import AvatarWriteback, JsonAPI


class AvatarB13Hook:
    def __init__(
        self,
        *,
        base_url: str,
        student_user_id: str,
        student_api_token: str,
        model: str = "gpt-5-nano",
        writer: Optional[AvatarWriteback] = None,
    ) -> None:
        # These fields must be populated from trusted server-side authentication.
        self.student_user_id = student_user_id
        self.writer = writer or AvatarWriteback(
            JsonAPI(base_url, student_api_token),
            model=model,
            expected_user_id=student_user_id,
        )
        self.chat_id: str | None = None
        self._lock = asyncio.Lock()

    async def start_session(self, title: str = "Avatar financial advising practice") -> str:
        """Call ONCE when the student begins an avatar practice session."""
        async with self._lock:
            if self.chat_id is None:
                self.chat_id = await asyncio.to_thread(
                    self.writer.start_session, title=title
                )
            return self.chat_id

    async def save_completed_exchange(
        self,
        *,
        turn_id: str,
        student_text: str,
        avatar_text: str,
    ) -> bool:
        """Call when BOTH transcription and avatar reply are final.

        Returns True if saved; False if the same turn_id was saved earlier.
        """
        async with self._lock:
            if self.chat_id is None:
                raise RuntimeError("Start the avatar session before saving turns")
            return await self.writer.append_turn_async(
                self.chat_id,
                turn_id=turn_id,
                student_text=student_text,
                avatar_text=avatar_text,
            )
