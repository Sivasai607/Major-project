import requests
s=requests.Session()
print('registering')
r=s.post('http://127.0.0.1:5000/register', data={'name':'testuser','email':'testuser@example.com','password':'pwd123','c_password':'pwd123'})
print('reg', r.status_code, 'success' if 'Successfully Registered' in r.text else 'fail')
print('logging in')
r=s.post('http://127.0.0.1:5000/login', data={'email':'testuser@example.com','password':'pwd123'}, allow_redirects=False)
print('login', r.status_code, r.headers.get('Location'), 'wasExists' if 'does not exist' in r.text else 'ok')
