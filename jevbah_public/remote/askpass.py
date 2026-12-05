"""SSH_ASKPASS helper: shows the ssh prompt and returns the answer to ssh; nothing is stored."""
import sys


def main() -> int:
    prompt = (sys.argv[1] if len(sys.argv) > 1 else "SSH authentication")[:300]
    low = prompt.lower()
    if "yes/no" in low or "fingerprint" in low:
        return 1   #host keys are confirmed in the application, never here
    import tkinter as tk
    from tkinter import simpledialog
    root = tk.Tk()
    root.withdraw()
    answer = simpledialog.askstring("SSH Authentication", prompt, show="*", parent=root)
    root.destroy()
    if answer is None:
        return 1
    sys.stdout.write(answer + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
