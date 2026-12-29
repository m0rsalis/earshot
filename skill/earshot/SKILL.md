---
name: earshot
description: Judge sound without hearing it. Use when asked to check, compare or improve music, sound effects, voices or loops in a project, or when a sound was generated or changed and somebody has to say whether it is any good.
---

# Judging sound with earshot

The tool is in `~/GitHub/earshot`; run it there with `uv run earshot ...`. README.md lists the commands.

1. Run `earshot set <folder> --role <music|loop|effect|voice>` first. Report every fault. Before believing one, look at the wave at the time it names: a drum stroke on the beat is no click.
2. Judge what the listener gets. When a program layers or cuts files itself, put them together with `earshot join` before judging.
3. Run `earshot look` with `--refs` when the person named something it should be like. Open the pictures with the Read tool.
4. For "is it better?", use `earshot blind` and give the folder, never the key, to a fresh agent. Say how the verdict came about.
5. After a repair, run `earshot compare old new`: the fault should be gone and nothing else should have moved.
6. Say what was measured and what is taste. Never claim to have heard it.
7. Never play a sound aloud to check it. Nothing here needs the loudspeakers.
