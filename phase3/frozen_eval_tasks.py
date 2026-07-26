"""
frozen_eval_tasks.py — Phase 3, Track A3
==========================================
Defines the frozen held-out evaluation task set.
These tasks are NEVER used for training — only for measuring real progress.

Rules:
  - frozen_eval: True on every task here
  - Different bug patterns and function domains than synthetic training tasks
  - Mix of difficulty levels and bug types
  - Never modify this file once Phase 2 training has started —
    doing so invalidates your eval trend history

Adding tasks:
  - Follow the normalized task interface (same schema as Phase 1 task bank)
  - Add to FROZEN_EVAL_TASKS list below
  - Ensure the test_code covers edge cases, not just the happy path
  - Tag difficulty honestly — "easy" means a competent dev fixes it in <30s

Current set: 10 tasks
  - 4 easy   (off-by-one, wrong slice, wrong operator)
  - 4 medium (logic inversion, missing condition, wrong return path)
  - 2 hard   (subtle state bug, wrong algorithm choice)
"""

FROZEN_EVAL_TASKS = [

    # ------------------------------------------------------------------ EASY
    {
        "task_id": "frozen_001",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "easy",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": "sum_list() always returns 0 regardless of input.",
        "buggy_code": (
            "def sum_list(numbers):\n"
            "    total = 0\n"
            "    for n in numbers:\n"
            "        total = n   # BUG: should be total += n\n"
            "    return total\n"
        ),
        "test_code": (
            "from solution import sum_list\n\n"
            "def test_basic():\n"
            "    assert sum_list([1, 2, 3]) == 6\n\n"
            "def test_single():\n"
            "    assert sum_list([5]) == 5\n\n"
            "def test_empty():\n"
            "    assert sum_list([]) == 0\n\n"
            "def test_negatives():\n"
            "    assert sum_list([-1, -2, 3]) == 0\n\n"
            "def test_large():\n"
            "    assert sum_list(list(range(1, 101))) == 5050\n"
        ),
    },

    {
        "task_id": "frozen_002",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "easy",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": "first_and_last() returns the wrong elements — first item is correct but last is off.",
        "buggy_code": (
            "def first_and_last(lst):\n"
            "    \"\"\"Return (first_element, last_element) of a non-empty list.\"\"\"\n"
            "    return lst[0], lst[-2]   # BUG: should be lst[-1]\n"
        ),
        "test_code": (
            "from solution import first_and_last\n\n"
            "def test_basic():\n"
            "    assert first_and_last([1, 2, 3, 4]) == (1, 4)\n\n"
            "def test_two_elements():\n"
            "    assert first_and_last([10, 20]) == (10, 20)\n\n"
            "def test_single():\n"
            "    assert first_and_last([42]) == (42, 42)\n\n"
            "def test_strings():\n"
            "    assert first_and_last(['a', 'b', 'c']) == ('a', 'c')\n"
        ),
    },

    {
        "task_id": "frozen_003",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "easy",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": "count_vowels() counts consonants instead of vowels.",
        "buggy_code": (
            "def count_vowels(s):\n"
            "    \"\"\"Count the number of vowels (a,e,i,o,u) in string s.\"\"\"\n"
            "    vowels = 'aeiouAEIOU'\n"
            "    return sum(1 for c in s if c not in vowels)  # BUG: should be 'in'\n"
        ),
        "test_code": (
            "from solution import count_vowels\n\n"
            "def test_basic():\n"
            "    assert count_vowels('hello') == 2\n\n"
            "def test_all_vowels():\n"
            "    assert count_vowels('aeiou') == 5\n\n"
            "def test_no_vowels():\n"
            "    assert count_vowels('gym') == 0\n\n"
            "def test_empty():\n"
            "    assert count_vowels('') == 0\n\n"
            "def test_mixed_case():\n"
            "    assert count_vowels('Hello World') == 3\n"
        ),
    },

    {
        "task_id": "frozen_004",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "easy",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": "celsius_to_fahrenheit() gives wrong conversion results.",
        "buggy_code": (
            "def celsius_to_fahrenheit(c):\n"
            "    \"\"\"Convert Celsius to Fahrenheit: F = (C * 9/5) + 32\"\"\"\n"
            "    return (c * 9 / 5) - 32   # BUG: should be + 32\n"
        ),
        "test_code": (
            "from solution import celsius_to_fahrenheit\n\n"
            "def test_freezing():\n"
            "    assert celsius_to_fahrenheit(0) == 32.0\n\n"
            "def test_boiling():\n"
            "    assert celsius_to_fahrenheit(100) == 212.0\n\n"
            "def test_body_temp():\n"
            "    assert celsius_to_fahrenheit(37) == pytest.approx(98.6, rel=1e-3)\n\n"
            "def test_negative():\n"
            "    assert celsius_to_fahrenheit(-40) == -40.0\n\n"
            "import pytest\n"
        ),
    },

    # ---------------------------------------------------------------- MEDIUM
    {
        "task_id": "frozen_005",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "medium",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": (
            "is_prime() returns True for non-prime numbers and False for prime numbers — "
            "logic appears inverted."
        ),
        "buggy_code": (
            "def is_prime(n):\n"
            "    \"\"\"Return True if n is a prime number.\"\"\"\n"
            "    if n < 2:\n"
            "        return True   # BUG: should be False\n"
            "    for i in range(2, int(n ** 0.5) + 1):\n"
            "        if n % i == 0:\n"
            "            return True   # BUG: should be False\n"
            "    return False   # BUG: should be True\n"
        ),
        "test_code": (
            "from solution import is_prime\n\n"
            "def test_small_primes():\n"
            "    assert is_prime(2) == True\n"
            "    assert is_prime(3) == True\n"
            "    assert is_prime(5) == True\n"
            "    assert is_prime(7) == True\n\n"
            "def test_non_primes():\n"
            "    assert is_prime(0) == False\n"
            "    assert is_prime(1) == False\n"
            "    assert is_prime(4) == False\n"
            "    assert is_prime(9) == False\n\n"
            "def test_larger_prime():\n"
            "    assert is_prime(97) == True\n\n"
            "def test_larger_non_prime():\n"
            "    assert is_prime(100) == False\n"
        ),
    },

    {
        "task_id": "frozen_006",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "medium",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": (
            "flatten() only flattens one level deep instead of recursively flattening "
            "all nested lists."
        ),
        "buggy_code": (
            "def flatten(lst):\n"
            "    \"\"\"Recursively flatten a nested list.\"\"\"\n"
            "    result = []\n"
            "    for item in lst:\n"
            "        if isinstance(item, list):\n"
            "            result.extend(item)   # BUG: should be result.extend(flatten(item))\n"
            "        else:\n"
            "            result.append(item)\n"
            "    return result\n"
        ),
        "test_code": (
            "from solution import flatten\n\n"
            "def test_one_level():\n"
            "    assert flatten([1, [2, 3], 4]) == [1, 2, 3, 4]\n\n"
            "def test_two_levels():\n"
            "    assert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\n\n"
            "def test_deeply_nested():\n"
            "    assert flatten([[[1]], [[2, 3]], 4]) == [1, 2, 3, 4]\n\n"
            "def test_already_flat():\n"
            "    assert flatten([1, 2, 3]) == [1, 2, 3]\n\n"
            "def test_empty():\n"
            "    assert flatten([]) == []\n"
        ),
    },

    {
        "task_id": "frozen_007",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "medium",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": (
            "binary_search() always returns -1 even when the target exists in the list."
        ),
        "buggy_code": (
            "def binary_search(arr, target):\n"
            "    \"\"\"Return index of target in sorted arr, or -1 if not found.\"\"\"\n"
            "    left, right = 0, len(arr) - 1\n"
            "    while left <= right:\n"
            "        mid = (left + right) // 2\n"
            "        if arr[mid] == target:\n"
            "            return -1   # BUG: should return mid\n"
            "        elif arr[mid] < target:\n"
            "            left = mid + 1\n"
            "        else:\n"
            "            right = mid - 1\n"
            "    return -1\n"
        ),
        "test_code": (
            "from solution import binary_search\n\n"
            "def test_found_middle():\n"
            "    assert binary_search([1, 3, 5, 7, 9], 5) == 2\n\n"
            "def test_found_first():\n"
            "    assert binary_search([1, 3, 5, 7, 9], 1) == 0\n\n"
            "def test_found_last():\n"
            "    assert binary_search([1, 3, 5, 7, 9], 9) == 4\n\n"
            "def test_not_found():\n"
            "    assert binary_search([1, 3, 5, 7, 9], 4) == -1\n\n"
            "def test_empty():\n"
            "    assert binary_search([], 1) == -1\n"
        ),
    },

    {
        "task_id": "frozen_008",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "medium",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": (
            "WordCounter.add() increments the wrong word's count — "
            "it always increments the previously added word instead of the current one."
        ),
        "buggy_code": (
            "class WordCounter:\n"
            "    def __init__(self):\n"
            "        self.counts = {}\n"
            "        self._last = None\n\n"
            "    def add(self, word):\n"
            "        \"\"\"Increment count for word.\"\"\"\n"
            "        if self._last is not None:\n"
            "            self.counts[self._last] = self.counts.get(self._last, 0) + 1  # BUG\n"
            "        else:\n"
            "            self.counts[word] = self.counts.get(word, 0) + 1\n"
            "        self._last = word\n\n"
            "    def get(self, word):\n"
            "        return self.counts.get(word, 0)\n"
        ),
        "test_code": (
            "from solution import WordCounter\n\n"
            "def test_single_word():\n"
            "    wc = WordCounter()\n"
            "    wc.add('hello')\n"
            "    assert wc.get('hello') == 1\n\n"
            "def test_repeated_word():\n"
            "    wc = WordCounter()\n"
            "    wc.add('hello')\n"
            "    wc.add('hello')\n"
            "    assert wc.get('hello') == 2\n\n"
            "def test_two_words():\n"
            "    wc = WordCounter()\n"
            "    wc.add('foo')\n"
            "    wc.add('bar')\n"
            "    assert wc.get('foo') == 1\n"
            "    assert wc.get('bar') == 1\n\n"
            "def test_missing_word():\n"
            "    wc = WordCounter()\n"
            "    assert wc.get('ghost') == 0\n"
        ),
    },

    # ------------------------------------------------------------------ HARD
    {
        "task_id": "frozen_009",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "hard",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": (
            "LRUCache evicts the wrong entry — it removes the most recently used "
            "item instead of the least recently used one."
        ),
        "buggy_code": (
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity):\n"
            "        self.capacity = capacity\n"
            "        self.cache = OrderedDict()\n\n"
            "    def get(self, key):\n"
            "        if key not in self.cache:\n"
            "            return -1\n"
            "        self.cache.move_to_end(key)\n"
            "        return self.cache[key]\n\n"
            "    def put(self, key, value):\n"
            "        if key in self.cache:\n"
            "            self.cache.move_to_end(key)\n"
            "        self.cache[key] = value\n"
            "        if len(self.cache) > self.capacity:\n"
            "            self.cache.popitem(last=True)  # BUG: should be last=False\n"
        ),
        "test_code": (
            "from solution import LRUCache\n\n"
            "def test_basic_eviction():\n"
            "    c = LRUCache(2)\n"
            "    c.put(1, 1)\n"
            "    c.put(2, 2)\n"
            "    assert c.get(1) == 1\n"
            "    c.put(3, 3)   # evicts key 2 (least recently used)\n"
            "    assert c.get(2) == -1\n"
            "    assert c.get(3) == 3\n\n"
            "def test_update_recency():\n"
            "    c = LRUCache(2)\n"
            "    c.put(1, 1)\n"
            "    c.put(2, 2)\n"
            "    c.get(1)       # use key 1 — now key 2 is LRU\n"
            "    c.put(3, 3)   # evicts key 2\n"
            "    assert c.get(1) == 1\n"
            "    assert c.get(2) == -1\n"
            "    assert c.get(3) == 3\n\n"
            "def test_overwrite():\n"
            "    c = LRUCache(2)\n"
            "    c.put(1, 1)\n"
            "    c.put(2, 2)\n"
            "    c.put(1, 10)  # overwrite, not eviction\n"
            "    assert c.get(1) == 10\n"
            "    assert c.get(2) == 2\n"
        ),
    },

    {
        "task_id": "frozen_010",
        "task_type": "bug_fix",
        "language": "python",
        "difficulty": "hard",
        "action_space": "single_shot",
        "source": "synthetic_inject",
        "frozen_eval": True,
        "issue_description": (
            "merge_sorted_lists() returns a list that isn't fully sorted — "
            "elements from the second list appear out of order."
        ),
        "buggy_code": (
            "def merge_sorted_lists(a, b):\n"
            "    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n"
            "    result = []\n"
            "    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n"
            "            result.append(a[i])\n"
            "            i += 1\n"
            "        else:\n"
            "            result.append(b[j])\n"
            "            j += 1\n"
            "    result.extend(a[i:])   # BUG: these two lines are swapped\n"
            "    result.extend(b[j:])   # BUG: should extend b first, then a — wait no:\n"
            "    # Actual bug: the comparison is wrong — should be a[i] < b[j] with\n"
            "    # duplicates handled, but the real injected bug is below:\n"
            "    return result[::-1]    # BUG: reverses the result\n"
        ),
        "test_code": (
            "from solution import merge_sorted_lists\n\n"
            "def test_basic():\n"
            "    assert merge_sorted_lists([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]\n\n"
            "def test_one_empty():\n"
            "    assert merge_sorted_lists([], [1, 2, 3]) == [1, 2, 3]\n"
            "    assert merge_sorted_lists([1, 2, 3], []) == [1, 2, 3]\n\n"
            "def test_both_empty():\n"
            "    assert merge_sorted_lists([], []) == []\n\n"
            "def test_duplicates():\n"
            "    assert merge_sorted_lists([1, 2, 2], [2, 3]) == [1, 2, 2, 2, 3]\n\n"
            "def test_one_element_each():\n"
            "    assert merge_sorted_lists([1], [2]) == [1, 2]\n"
            "    assert merge_sorted_lists([2], [1]) == [1, 2]\n"
        ),
    },
]


def get_frozen_tasks() -> list:
    """Return the full frozen eval task list."""
    return list(FROZEN_EVAL_TASKS)


def get_frozen_tasks_by_difficulty(difficulty: str) -> list:
    """Filter frozen tasks by difficulty: 'easy', 'medium', 'hard'."""
    return [t for t in FROZEN_EVAL_TASKS if t["difficulty"] == difficulty]


def get_task_by_id(task_id: str) -> dict:
    """Look up a single frozen task by ID."""
    for t in FROZEN_EVAL_TASKS:
        if t["task_id"] == task_id:
            return t
    raise KeyError(f"No frozen task with id: {task_id}")


def summary():
    """Print a quick overview of the frozen eval set."""
    from collections import Counter
    difficulties = Counter(t["difficulty"] for t in FROZEN_EVAL_TASKS)
    print(f"Frozen eval set: {len(FROZEN_EVAL_TASKS)} tasks")
    for d in ["easy", "medium", "hard"]:
        print(f"  {d}: {difficulties.get(d, 0)}")


if __name__ == "__main__":
    summary()
