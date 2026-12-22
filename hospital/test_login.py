"""Login tests with isolated fake users, no production sessions."""
import unittest
from unittest.mock import patch,MagicMock
from fastapi import HTTPException,Response
import api


class LoginTests(unittest.TestCase):
    def setUp(self):
        self.db=MagicMock()
        self.db.execute.return_value.fetchone.return_value={'id':1,'name':'Demo','password':'stub'}
        for item in (patch.object(api,'attempts',[]),patch.object(api,'db',return_value=MagicMock(__enter__=lambda _:self.db)),
                     patch.object(api.ph.__class__,'verify',return_value=False)):
            item.start()
            self.addCleanup(item.stop)

    def attempt(self,email):
        return api.login(api.Credentials(email=email,password='test-only'),Response())

    def denied(self,email,status):
        with self.assertRaises(HTTPException) as caught:
            self.attempt(email)
        self.assertEqual(caught.exception.status_code,status)
        return caught.exception

    def test_user_and_expiration(self):
        with patch.object(api.time,'monotonic',return_value=100) as clock:
            for _ in range(12):
                self.denied(' A@example.org ',401)
            clock.return_value=115
            blocked=self.denied('a@example.org',429)
            self.assertEqual(blocked.headers['Retry-After'],'45')
            api.ph.verify.return_value=True
            self.assertTrue(self.attempt('b@example.org'))
            self.denied('a@example.org',429)
            clock.return_value=160
            self.assertTrue(self.attempt('a@example.org'))

    def test_clear_only_successful_user(self):
        self.denied('a@example.org',401)
        self.denied('b@example.org',401)
        api.ph.verify.return_value=True
        self.assertTrue(self.attempt('A@example.org'))
        self.assertEqual([a[1] for a in api.attempts],['b@example.org'])

    def test_unknown_user_and_error(self):
        self.db.execute.return_value.fetchone.return_value=None
        self.denied('unknown@example.org',401)
        self.db.execute.side_effect=RuntimeError('database unavailable')
        with self.assertRaises(RuntimeError):
            self.attempt('unavailable@example.org')
        self.assertEqual(len(api.attempts),1)


if __name__=='__main__':
    unittest.main()
