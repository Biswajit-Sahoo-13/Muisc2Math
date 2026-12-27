# The radio

[Open it](https://biswajit-sahoo-13.github.io/Muisc2Math/). It is one web page in [`site/home/`](../site/home/), and it works on your own computer:
a song that you put in is not sent anywhere.

## What it opens

| You put in | What happens |
|---|---|
| A song (MP3, WAV, FLAC, M4A, OGG) | It plays from its waves, and the score writes it down as equations |
| A video (MP4, WebM) | The same, and the picture plays along |
| An `.m2m` file | It plays, and its equations are written out |
| A `.txt` with equations | It plays. The page saves such files, and you can write your own |

Up to four minutes on a computer, and 90 seconds on a phone.

## YouTube links

YouTube gives its sound to no website. Paste a link next to the heading,
and the page lets you choose:

- **Listen along**, with nothing to install: the video plays in a small window, you share its
  sound in Chrome or Edge, and the radio takes it in. It lasts as long as the song.
- **In the background**: the engine on your own computer fetches it in a few seconds.

There are two engines to choose from:

- **On Windows, without Python:** get
  [`Music2Math-engine.exe`](https://biswajit-sahoo-13.github.io/Muisc2Math/Music2Math-engine.exe)
  (110 KB), open it once and press *Set it up*. It gets [yt-dlp](https://github.com/yt-dlp/yt-dlp)
  (about 23 MB) from its own page, keeps it only if the fingerprint is the published one, and
  lets the radio's page start it from then on; your browser asks first. You remove it in Windows'
  list of apps. The program is not signed, so Windows warns the first time: *More info*, then
  *Run anyway*. Its source is one file, [`engine/windows/Engine.cs`](../engine/windows/Engine.cs),
  and `python tools/build_windows_engine.py` builds it with the compiler that is part of Windows.
- **With Python, on any system:**

  ```bash
  pip install yt-dlp              # a separate program that reads YouTube
  python src/engine.py start      # starts the engine without a window and opens the radio
  ```

  On Windows, `start-radio.bat` does the same with a double-click. The first time it asks whether
  the web page may start the engine by itself; that registers `music2math:` links for your
  account, and `python src/engine.py forget` takes it back. `python src/engine.py stop` ends it.

Either engine listens to your own computer only, and ends by itself after three hours without work.

YouTube's terms allow copies only with permission: use it for your own videos and for free
ones, such as Creative Commons.

## Hosting it yourself

It is plain HTML and JavaScript without a build step or a database, so any web server
can host the folder [`site/home/`](../site/home/). The page loads [three.js](https://threejs.org) (MIT) from cdnjs, and Zalando
Sans and STIX Two (both OFL) from Google Fonts. Your song never leaves your computer.
