# earshot

Claude cannot hear. This tool lets it judge sound anyway: it measures audio files, draws them as pictures that can be read, compares them with references, and takes the names away for a blind verdict. It works for the sound of a game as well as for a podcast or a voice prompt.

Everything runs on this computer. Nothing is uploaded, and nothing is downloaded behind your back.

## Start

```bash
uv run earshot look song.m4a --role music
```

Reads wav, flac, ogg and mp3 directly; m4a, aac and the rest through `afconvert` (macOS) or `ffmpeg`.

## What it can answer

| Question | Command |
|---|---|
| What is this sound like, and is anything wrong with it? | `earshot look FILE --role music` |
| Is it like the pieces I want it to be like? | `earshot look FILE --role music --refs REFERENCE...` |
| Is anything broken in this folder? | `earshot set FOLDER --role effect` |
| Which of these similar sounds does not belong? | `earshot set FOLDER --role music --alike` |
| Did my change make a difference one would hear? | `earshot compare OLD NEW` |
| Does one hear where the loop starts again? | `earshot loop FILE` |
| Can the voice be followed over the music? | `earshot heard VOICE --over MUSIC --back-gain -8` |
| What would a listener understand? | `earshot speech FILES --texts lines.json --language cs` |
| Which one is better, without knowing which is new? | `earshot blind A B C --key elsewhere/key.json` |
| How does it sound once the game has put the layers together? | `earshot join out.wav bass.m4a+drums.m4a bass2.m4a+drums2.m4a` |

`--role` says what the sound is for (`music`, `loop`, `effect`, `voice`), because that decides what is a fault: a click is damage in music and the point of a gunshot.

`set --strict` exits with 1 when something is broken, for a build.

## How to judge with it

1. **Broken first.** `set` over everything. Faults are measured and need no taste.
2. **Then the pictures.** `look` draws the wave with its loudness, the spectrogram and the harmony. Read them: where does it build, where is it empty, what covers what.
3. **Against references.** "Darker" and "more punch" mean something only next to an example. `--refs` lists how far each trait lies outside the group, in units of the group's own spread. Beyond about 2 one hears it.
4. **Blind for taste.** Before saying that the new version is better, run `blind`, let somebody who has not seen the key (a fresh agent) rank the pictures and numbers, then open the key.

## What it cannot do

It does not know whether something is beautiful, moving or annoying. It finds damage, imbalance, monotony and difference, and those are worth finding before a person spends an evening listening. The last word belongs to ears.

Measured on 23 finished pieces of music with known tempo, it read 21 right to within one beat a minute; the other two it heard at 4/3 and 4/5 of the speed. The key is a guess, and `key_sure` below 0.1 means that it does not know.

## Tests

```bash
uv run python -m unittest
```

They use generated signals whose answer is known: a tone at -20 LUFS, a drum at 120 beats a minute, a loop with a jump in it. Each measure is asked about a sound that has the thing and one that has not.

`earshot speech` needs one more package (`uv run --with mlx-audio earshot speech ...`, Apple silicon only) and a Whisper model that is already in the Hugging Face cache or a folder named in `EARSHOT_MODEL`. The tests cover the counting of words, not the model.
