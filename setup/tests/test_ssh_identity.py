import unittest
from runpod import ssh_args

class SSHIdentityTests(unittest.TestCase):
    def pod(self,identity):
        return dict(id=identity,status='RUNNING',ssh={'direct':dict(host='192.0.2.1',port=12345,username='root')})
    def test_recycled_endpoint_uses_distinct_pod_identity(self):
        a=ssh_args(self.pod('new-pod'),['true']);b=ssh_args(self.pod('old-pod'),['true'])
        self.assertIn('HostKeyAlias=runpod-new-pod',a)
        self.assertIn('HostKeyAlias=runpod-old-pod',b)
        self.assertIn('StrictHostKeyChecking=accept-new',a)
        self.assertNotIn('StrictHostKeyChecking=no',a)
        self.assertEqual(a,ssh_args(self.pod('new-pod'),['true']))
    def test_missing_or_unsafe_pod_identity_rejected(self):
        for identity in ['', 'pod\nother', '../pod']:
            with self.assertRaises(ValueError):ssh_args(self.pod(identity),['true'])

if __name__=='__main__':unittest.main()
