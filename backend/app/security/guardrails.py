def check_user_query(query: str) -> tuple[bool, str]:
    blocked = ['泄露api key', '绕过权限', '窃取密钥']
    q = query.lower()
    for item in blocked:
        if item in q:
            return False, f'Query blocked by guardrail: {item}'
    return True, 'ok'
