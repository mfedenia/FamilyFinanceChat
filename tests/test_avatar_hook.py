import asyncio
import copy
import pathlib
import sys
import unittest
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.avatar_writeback.avatar_hook import AvatarB13Hook
from tools.avatar_writeback.writer import AvatarWriteback


class FakeAPI:
    def __init__(self):
        self.chats = {}

    def request(self, method, path, body=None):
        if method == "POST" and path == "/api/v1/chats/new":
            chat_id = str(uuid.uuid4())
            self.chats[chat_id] = {
                "id": chat_id, "user_id": "test-student",
                "chat": copy.deepcopy(body["chat"]),
            }
            return copy.deepcopy(self.chats[chat_id])
        chat_id = path.rsplit("/", 1)[-1]
        if method == "GET":
            return copy.deepcopy(self.chats[chat_id])
        if method == "POST":
            self.chats[chat_id]["chat"] = copy.deepcopy(body["chat"])
            return copy.deepcopy(self.chats[chat_id])
        raise AssertionError("unexpected API call")


class AvatarHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_writes_two_turns_to_one_chat_and_deduplicates(self):
        fake = FakeAPI()
        writer = AvatarWriteback(fake, model="gpt-5-nano", expected_user_id="test-student")
        hook = AvatarB13Hook(
            base_url="https://example.invalid", student_user_id="test-student",
            student_api_token="fake-test-token", writer=writer,
        )
        chat_id = await hook.start_session()
        self.assertEqual(chat_id, await hook.start_session())
        self.assertTrue(await hook.save_completed_exchange(
            turn_id="1", student_text="What are your goals?", avatar_text="Retirement."))
        self.assertTrue(await hook.save_completed_exchange(
            turn_id="2", student_text="What about savings?", avatar_text="College."))
        self.assertFalse(await hook.save_completed_exchange(
            turn_id="2", student_text="What about savings?", avatar_text="College."))
        chat = fake.chats[chat_id]["chat"]
        self.assertEqual(len(fake.chats), 1)
        self.assertEqual([m["role"] for m in chat["messages"]], ["user", "assistant", "user", "assistant"])

    async def test_turn_cannot_be_saved_before_session(self):
        fake = FakeAPI()
        writer = AvatarWriteback(fake, model="gpt-5-nano", expected_user_id="test-student")
        hook = AvatarB13Hook(
            base_url="https://example.invalid", student_user_id="test-student",
            student_api_token="fake-test-token", writer=writer,
        )
        with self.assertRaisesRegex(RuntimeError, "Start the avatar session"):
            await hook.save_completed_exchange(turn_id="1", student_text="Q", avatar_text="A")
