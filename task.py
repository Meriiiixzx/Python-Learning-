"""A tiny command-line to-do list for a beginner Python project."""

import json
from pathlib import Path

TASKS_FILE = Path(__file__).with_name("tasks.json")


def load_tasks():
    """Load saved tasks, or return an empty list on first run."""
    if not TASKS_FILE.exists():
        return []
    try:
        return json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        print("Couldn't read tasks.json. Starting with an empty list.")
        return []


def save_tasks(tasks):
    TASKS_FILE.write_text(json.dumps(tasks, indent=2), encoding="utf-8")


def show_tasks(tasks):
    if not tasks:
        print("No tasks yet. Choose 'a' to add one.")
        return
    for number, task in enumerate(tasks, start=1):
        mark = "✓" if task["done"] else " "
        print(f"{number}. [{mark}] {task['title']}")


def main():
    tasks = load_tasks()
    print("Day 3 To-Do List")

    while True:
        print("\n[a] Add  [v] View  [d] Mark done  [q] Quit")
        choice = input("Choose an option: ").strip().lower()

        if choice == "a":
            title = input("Task name: ").strip()
            if title:
                tasks.append({"title": title, "done": False})
                save_tasks(tasks)
                print("Task added!")
            else:
                print("Task name can't be empty.")
        elif choice == "v":
            show_tasks(tasks)
        elif choice == "d":
            show_tasks(tasks)
            if tasks:
                try:
                    number = int(input("Task number to mark done: "))
                    if 1 <= number <= len(tasks):
                        tasks[number - 1]["done"] = True
                        save_tasks(tasks)
                        print("Task marked done!")
                    else:
                        print("That task number doesn't exist.")
                except ValueError:
                    print("Please enter a whole number.")
        elif choice == "q":
            print("See you next time!")
            break
        else:
            print("Please choose a, v, d, or q.")


if __name__ == "__main__":
    main()
