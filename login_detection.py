from collections import defaultdict, deque
from time import time

login_attempts = defaultdict(deque)

MAX_ATTEMPTS = 5
TIME_WINDOW = 60


def detect_brute_force(ip_address):

    current_time = time()

    attempts = login_attempts[ip_address]

    while attempts and current_time - attempts[0] > TIME_WINDOW:
        attempts.popleft()

    attempts.append(current_time)

    if len(attempts) >= MAX_ATTEMPTS:
        return True

    return False