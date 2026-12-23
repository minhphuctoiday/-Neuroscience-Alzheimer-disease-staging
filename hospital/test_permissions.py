"""Integration tests using temporary tables on the local PostgreSQL service."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import unittest
from fastapi import HTTPException
import api


class Permissions(unittest.TestCase):
    def setUp(self):
        connection = api.db()
        self.addCleanup(connection.close)
        self.addCleanup(connection.rollback)
        # Session-local tables shadow the app tables. No fixture writes in public.
        connection.execute("SET LOCAL search_path TO pg_temp")
        sql = Path(api.__file__).with_name('schema.sql').read_text(encoding='utf-8-sig')
        connection.execute(sql.replace('create table if not exists', 'create temporary table'))
        connection.execute("""insert into users(id,name,email,role,password)
            values(1,'A','a@test','doctor','fake'),(2,'B','b@test','doctor','fake'),
                  (3,'C','c@test','admin','fake');
            insert into patients(id,name,note) values(1,'Example','private');
            insert into studies(id,patient,author) values(1,1,1),(2,1,2);
            insert into images(study,idx,content) values(1,0,'sample');""")

        @contextmanager
        def fake_db():
            yield connection

        db = patch.object(api,'db',fake_db)
        db.start()
        self.addCleanup(db.stop)
        self.a = dict(id=1,role='doctor',name='A')
        self.b = dict(id=2,role='doctor',name='B')
        self.admin = dict(id=3,role='admin',name='C')

    def test_state_and_admin_fields(self):
        for doctor in [self.a,self.b]:
            state = api.state(doctor)
            self.assertEqual(state['counts']['total'],1)
            self.assertEqual([s['author'] for s in state['studies']], [doctor['id']])
        self.assertEqual(api.state(self.admin)['patients'],[])
        api.settings(api.Settings(model='attn_mil',fold=0,screen_fold=3,viewpatients=True),self.admin)
        state = api.state(self.admin)
        self.assertEqual(state['settings']['screen_fold'],3)
        self.assertEqual(state['settings']['fold'],0)
        self.assertEqual(set(state['patients'][0]),{'id','name','sex','year'})
        self.assertEqual(state['studies'],[])
        self.assertEqual(state['counts']['total'],2)

    def test_report_slice_selection(self):
        with api.db() as c:
            c.execute('update studies set total=6 where id=1')
        def submit(slices, version=0, finish=False):
            api.review(1,api.Review(note='test',net=0,finish=finish,version=version,slices=slices),self.a)
        for invalid in [[-1],[6],[1,1]]:
            with self.assertRaises(HTTPException) as caught:
                submit(invalid)
            self.assertEqual(caught.exception.status_code,422)
        submit([4,0,2])
        self.assertEqual(api.state(self.a)['studies'][0]['snapshot']['slices'],[4,0,2])
        submit([2,1],1,True)
        with self.assertRaises(HTTPException):
            submit([5],2,True)
        self.assertEqual(api.state(self.a)['studies'][0]['snapshot']['slices'],[2,1])

    def test_progress_is_scoped_to_owner_and_job(self):
        with patch.object(api, 'active_progress', (self.a['id'], 'job-a', 2)):
            self.assertEqual(api.progress('job-a', self.a), {'phase': 2})
            self.assertIsNone(api.progress('job-a', self.b)['phase'])
            self.assertIsNone(api.progress('job-b', self.a)['phase'])
        self.assertIsNone(api.progress('job-a', self.a)['phase'])

    def test_case_access_and_lock(self):
        with self.assertRaises(HTTPException) as error:
            api.image(1,0,self.b)
        self.assertEqual(error.exception.status_code,404)
        self.assertEqual(api.image(1,0,self.a).body,b'sample')
        for finish in [False, True]:
            review = api.Review(note='test', net=0, finish=finish, version=int(finish))
            with self.assertRaises(HTTPException):
                api.review(1,review,self.b)
            self.assertTrue(api.review(1,review,self.a))
        with self.assertRaises(HTTPException):
            api.review(1,api.Review(note='change',net=0,finish=False,version=2),self.a)


if __name__ == '__main__':
    unittest.main(verbosity=2)
