# Tutorial: week 1 solutions, line by line

This explains the code in four notebooks, line by line:

| Part | Notebook | What it builds | Models used |
|---|---|---|---|
| 1 | [day2 SOLUTION.ipynb](solutions/day2%20SOLUTION.ipynb) | a web page summarizer | `llama3.2`, on your computer |
| 2 | [week1 SOLUTION.ipynb](solutions/week1%20SOLUTION.ipynb) | a technical question answerer | `gpt-4o-mini` (OpenAI) and `llama3.2` |
| 3 | [week1 EXERCISE.ipynb](week1%20EXERCISE.ipynb) | your own question answerer | `gpt-4o-mini` |
| 4 | [week1 EXERCISE REPURPOSE.ipynb](week1%20EXERCISE%20REPURPOSE.ipynb) | a maths tutor that reads a photo | `gpt-4o-mini` and `gemma4:e2b-it-qat` |

## The big idea

All four notebooks do the same three things:

1. Build some text to send (the **prompt**).
2. Send it to a model.
3. Show the reply.

Only the details change: where the text comes from, which model answers, and how the reply appears.

A notebook is made of **cells**. Run them from the top down, because later cells use things that
earlier cells create. A line starting with `#` is a **comment**: a note for people, which Python
ignores.

---

## First: the OpenAI chat completions call

Most of the model calls in these notebooks use one method from OpenAI's library, called
**chat completions**: you send a conversation, and the model sends back the next message.

```python
response = client.chat.completions.create(model="...", messages=[...])
reply = response.choices[0].message.content
```

| Piece | Meaning |
|---|---|
| `client` | the object made with `OpenAI()`. The notebooks name it `openai` or `ollama` |
| `.chat.completions.create(...)` | "create the next message in this chat" |
| `model=` | which model answers |
| `messages=` | the conversation: a list of dictionaries, each with a `role` and a `content` |
| `stream=True` | optional: send the reply back in pieces as it is written |
| `response.choices[0].message.content` | the reply text, without streaming |
| `chunk.choices[0].delta.content` | the new piece of text, with streaming |

The roles are `system` (the model's job), `user` (your request) and `assistant` (a reply from the
model, included when you continue a conversation). The model remembers nothing between calls, so
everything it needs must be in `messages`.

Here is how it appears in different notebook cells.

**Week 1 solution: system and user messages, streamed** (Part 2)

```python
stream = openai.chat.completions.create(model=MODEL_GPT, messages=messages,stream=True)
```

**Week 1 exercise: just a user message, written inside the call** (Part 3)

```python
stream = openai.chat.completions.create(
    model=MODEL_GPT,
    messages=[{"role": "user", "content": question}],
    stream=True,
)
```

**Repurposed exercise: text and a photo** (Part 4). Here `content` is a list instead of a string:

```python
"content": [
    {"type": "text", "text": question},
    {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
    },
],
```

**Repurposed exercise: the same method, pointed at your own computer** (Part 4)

```python
ollama = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

stream = ollama.chat.completions.create(
    model=MODEL_GEMMA,
    messages=messages,   # same messages (system prompt + photo) as the GPT call
    stream=True,
)
```

Ollama accepts requests in the same shape as OpenAI, so only the address and model name change.
Parts 1 and 2 use Ollama's own library instead, with `ollama.chat(...)`.

---

# Part 1: summarize a web page (day 2)

The model runs locally through **Ollama**, a free program that runs models on your own computer.
There are no API charges, and the page text is not sent to a model company. The trade-off is that a
small local model is much less capable than a large paid one.

## Before you run it

1. Install Ollama from [ollama.com](https://ollama.com).
2. Visit <http://localhost:11434/>. You should see `Ollama is running`. If not, run `ollama serve`
   in a terminal.
3. Download the model once, by running `ollama pull llama3.2` in a terminal.

`localhost` means "this computer". `11434` is the **port**, a numbered door that Ollama listens on.

## Step by step

### 1. Imports

```python
# imports

import requests
from bs4 import BeautifulSoup
from IPython.display import Markdown, display
import ollama
```

An **import** loads code that someone else wrote, so you can use it.

| Line | Meaning |
|---|---|
| `import requests` | a library that downloads web pages |
| `from bs4 import BeautifulSoup` | from the `bs4` library, take `BeautifulSoup`, which reads HTML |
| `from IPython.display import Markdown, display` | tools for showing formatted text in a notebook |
| `import ollama` | the library that talks to the Ollama program |

### 2. The model name

```python
# Constants

MODEL = "llama3.2"
```

`MODEL = "llama3.2"` stores a **string** (text in quotes) in a **variable** (a named box). Capital
letters are a habit that means "a constant: set once, not changed". To try another model, you only
change this line.

### 3. The Website class

```python
# A class to represent a Webpage

class Website:
    """
    A utility class to represent a Website that we have scraped
    """
    url: str
    title: str
    text: str

    def __init__(self, url: str):
        """
        Create this Website object from the given url using the BeautifulSoup library
        """
        self.url = url
        response = requests.get(url)
        soup = BeautifulSoup(response.content, 'html.parser')
        title = soup.title.string if soup.title else None
        self.title = str(title) if title else "No title found"
        body = soup.body
        if body:
            for irrelevant in body(["script", "style", "img", "input"]):
                irrelevant.decompose()
            self.text = body.get_text(separator="\n", strip=True)
        else:
            self.text = ""
```

A **class** is a template for making **objects**. Each `Website` object holds the details of one web
page. **Scraping** means reading a web page with code.

**Indentation matters.** The spaces at the start of a line show what belongs inside what.

| Line | Meaning |
|---|---|
| `class Website:` | start a template called `Website` |
| `""" ... """` | a **docstring**: a description of the class or function, over several lines |
| `url: str` | a note that `url` will hold a string. This is a **type hint**: it does not store anything |
| `title: str` | the same, for the page title |
| `text: str` | the same, for the page text |
| `def __init__(self, url: str):` | the **constructor**: it runs automatically when you write `Website(...)`. `self` is the object being made, and `url` is the address you pass in |
| `self.url = url` | save the address on the object |
| `response = requests.get(url)` | download the page. This is where the internet is used |
| `soup = BeautifulSoup(response.content, 'html.parser')` | turn the raw HTML into a structure you can search |
| `title = soup.title.string if soup.title else None` | if the page has a title tag, take its text, otherwise use `None` ("nothing") |
| `self.title = str(title) if title else "No title found"` | save the title as a string, or a fallback message |
| `body = soup.body` | the main part of the page |
| `if body:` | only carry on if the page has a body |
| `for irrelevant in body([...]):` | loop over every script, style, image and input box in the body |
| `irrelevant.decompose()` | delete that item, because it is not readable text |
| `self.text = body.get_text(separator="\n", strip=True)` | collect the remaining text. `separator="\n"` puts pieces on new lines, and `strip=True` trims extra spaces |
| `else:` | what to do if there was no body |
| `self.text = ""` | use an empty string |

The form `A if condition else B` means "A when the condition is true, otherwise B".

### 4. Try it out

```python
# Let's try one out

ed = Website("https://edwarddonner.com")
print(ed.title)
print(ed.text)
```

| Line | Meaning |
|---|---|
| `ed = Website("https://edwarddonner.com")` | make a `Website` object. This runs `__init__` |
| `print(ed.title)` | show the title. The dot means "the `title` belonging to `ed`" |
| `print(ed.text)` | show the page text |

### 5. The system prompt

```python
# Define our system prompt - you can experiment with this later, changing the last sentence to 'Respond in markdown in Spanish."

system_prompt = "You are an assistant that analyzes the contents of a website \
and provides a short summary, ignoring text that might be navigation related. \
Respond in markdown."
```

A **system prompt** tells the model its job and its tone.

| Line | Meaning |
|---|---|
| `system_prompt = "You are ... \` | start a string. The `\` at the end means it carries on onto the next line |
| `and provides ... \` | the middle of the same string |
| `Respond in markdown."` | the end. **Markdown** is simple formatting, such as `**bold**` |

### 6. The user prompt

```python
# A function that writes a User Prompt that asks for summaries of websites:

def user_prompt_for(website):
    user_prompt = f"You are looking at a website titled {website.title}"
    user_prompt += "The contents of this website is as follows; \
please provide a short summary of this website in markdown. \
If it includes news or announcements, then summarize these too.\n\n"
    user_prompt += website.text
    return user_prompt
```

A **user prompt** is the request itself. A **function** is a named block of code that runs only when
you call it.

| Line | Meaning |
|---|---|
| `def user_prompt_for(website):` | define a function that takes a `Website` object |
| `user_prompt = f"... {website.title}"` | an **f-string**: `{website.title}` is replaced by the real title |
| `user_prompt += "The contents ... \` | `+=` means "add to the end of" |
| `please provide ... \` | the string continues |
| `If it includes ... \n\n"` | the string ends. `\n` is a new line, so `\n\n` leaves a blank line |
| `user_prompt += website.text` | add the page text |
| `return user_prompt` | hand the finished text back to the caller |

**Small flaw:** nothing separates the title from the next sentence, so the model sees
`...titled Home - Edward DonnerThe contents...`. To fix it, put `\n` just before the closing quote of
the f-string.

### 7. The messages

```python
# See how this function creates exactly the format above

def messages_for(website):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt_for(website)}
    ]
```

Ollama and OpenAI expect the same shape: a **list** `[ ]` of **dictionaries** `{ }`. A dictionary
stores `key: value` pairs.

| Line | Meaning |
|---|---|
| `def messages_for(website):` | define a function that builds the messages |
| `return [` | hand back a list, which starts here |
| `{"role": "system", "content": system_prompt},` | first message: the model's job |
| `{"role": "user", "content": user_prompt_for(website)}` | second message: the request, built by the function above |
| `]` | end of the list |

### 8. Calling the model

```python
# And now: call the Ollama function instead of OpenAI

def summarize(url):
    website = Website(url)
    messages = messages_for(website)
    response = ollama.chat(model=MODEL, messages=messages)
    return response['message']['content']
```

| Line | Meaning |
|---|---|
| `def summarize(url):` | one function that does the whole job |
| `website = Website(url)` | download and clean the page |
| `messages = messages_for(website)` | build the two messages |
| `response = ollama.chat(model=MODEL, messages=messages)` | send them to the model and wait for the answer. This can take a while |
| `return response['message']['content']` | from the response, take the `message`, then its text (`content`) |

```python
summarize("https://edwarddonner.com")
```

This calls the function. A notebook shows the value of a cell's last line, so you see the raw string,
with `\n` characters in it.

### 9. Showing it nicely

```python
# A function to display this nicely in the Jupyter output, using markdown

def display_summary(url):
    summary = summarize(url)
    display(Markdown(summary))
```

| Line | Meaning |
|---|---|
| `def display_summary(url):` | define a function for readable output |
| `summary = summarize(url)` | get the summary text |
| `display(Markdown(summary))` | treat the text as Markdown, then show it formatted |

```python
display_summary("https://edwarddonner.com")
```

This summarizes the same page again, formatted. It is a new model call, so the wording may differ.

### 10. More websites

```python
display_summary("https://cnn.com")
```

```python
display_summary("https://anthropic.com")
```

Each line summarizes a different page. This simple scraper does not work everywhere:

- Pages built by **JavaScript** in the browser may come back nearly empty. A tool such as Selenium,
  which drives a real browser, gets around this.
- Some protected sites refuse the request with a **403** ("forbidden") error.

---

# Part 2: the technical question answerer (week 1)

You ask a question about code. First OpenAI's model answers, then the local one, so you can compare.

## Before you run it

- Keep Ollama running, with `llama3.2` downloaded (see Part 1).
- You need an OpenAI **API key**, the password that identifies you and is how you get billed. Put it
  in a file called `.env` as `OPENAI_API_KEY=your-key-here`. Never share or commit that file.

## Step by step

### 1. Imports

```python
# imports

from dotenv import load_dotenv
from IPython.display import Markdown, display, update_display
from openai import OpenAI
import ollama
```

| Line | Meaning |
|---|---|
| `from dotenv import load_dotenv` | a tool that reads your `.env` file |
| `from IPython.display import Markdown, display, update_display` | as before, plus `update_display`, which replaces output already on screen |
| `from openai import OpenAI` | the class used to talk to OpenAI |
| `import ollama` | the library for the local model |

### 2. The model names

```python
# constants

MODEL_GPT = 'gpt-4o-mini'
MODEL_LLAMA = 'llama3.2'
```

Two constants, one per model. Single quotes and double quotes both make strings. If OpenAI reports
that the model is not found, replace the first name with a current one.

### 3. Set up

```python
# set up environment

load_dotenv()
openai = OpenAI()
```

| Line | Meaning |
|---|---|
| `load_dotenv()` | read `.env` and make its values available to Python |
| `openai = OpenAI()` | create a **client**, your connection to OpenAI. It finds `OPENAI_API_KEY` by itself |

### 4. The question

```python
# here is the question; type over this to ask something new

question = """
Please explain what this code does and why:
yield from {book.get("author") for book in books if book.get("author")}
"""
```

`question = """ ... """` stores a string that spans several lines. The line of code inside it is only
text: Python does not run it. It is what you are asking about.

In case you are curious, this is what that code means:

| Piece | Meaning |
|---|---|
| `for book in books` | look at each book |
| `if book.get("author")` | keep only books that have an author. `.get` gives `None` instead of an error when there is none |
| `{ ... }` | build a **set**, a collection with no duplicates and no guaranteed order |
| `yield from` | inside a function, hand back the items one at a time |

### 5. The prompts

```python
# prompts

system_prompt = "You are a helpful technical tutor who answers questions about python code, software engineering, data science and LLMs"
user_prompt = "Please give a detailed explanation to the following question: " + question
```

| Line | Meaning |
|---|---|
| `system_prompt = "..."` | the model's role: a technical tutor |
| `user_prompt = "..." + question` | `+` joins two strings, so your question goes after the instruction |

### 6. The messages

```python
# messages

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt}
]
```

| Line | Meaning |
|---|---|
| `messages = [` | start a list |
| `{"role": "system", "content": system_prompt},` | the role message |
| `{"role": "user", "content": user_prompt}` | the question message |
| `]` | end of the list |

The same `messages` list is sent to both models.

### 7. GPT answers, with streaming

```python
# Get gpt-4o-mini to answer, with streaming

stream = openai.chat.completions.create(model=MODEL_GPT, messages=messages,stream=True)
    
response = ""
display_handle = display(Markdown(""), display_id=True)
for chunk in stream:
    response += chunk.choices[0].delta.content or ''
    response = response.replace("```","").replace("markdown", "")
    update_display(Markdown(response), display_id=display_handle.display_id)
```

**Streaming** means the reply arrives in small pieces while it is being written, so you see it grow,
instead of waiting for the whole thing.

| Line | Meaning |
|---|---|
| `stream = openai.chat.completions.create(...)` | send the question. `stream=True` asks for pieces. This call costs money |
| `response = ""` | an empty string to collect the pieces in |
| `display_handle = display(Markdown(""), display_id=True)` | show an empty output area, and keep a **handle** so it can be changed later |
| `for chunk in stream:` | repeat for each piece as it arrives |
| `response += chunk.choices[0].delta.content or ''` | add the new text to what you have |
| `response = response.replace(...)` | remove every triple backtick and every word "markdown" |
| `update_display(...)` | redraw the output area with the text so far |

Follow the path of `chunk.choices[0].delta.content`:

| Part | Meaning |
|---|---|
| `chunk` | one piece sent by OpenAI |
| `.choices` | a list of possible answers |
| `[0]` | the first one (Python counts from 0) |
| `.delta` | what is new since the last piece |
| `.content` | the new text |

`or ''` covers pieces that carry no text: `content` is then `None`, and an empty string is used
instead, because Python cannot add `None` to a string.

**Small flaw:** the `replace` line is meant to stop stray formatting marks from spoiling the display.
It also removes real code blocks, and the word "markdown" wherever the answer uses it. To keep them,
delete that line.

### 8. Llama answers

```python
# Get Llama 3.2 to answer

response = ollama.chat(model=MODEL_LLAMA, messages=messages)
reply = response['message']['content']
display(Markdown(reply))
```

| Line | Meaning |
|---|---|
| `response = ollama.chat(model=MODEL_LLAMA, messages=messages)` | send the same messages to the local model. There is no streaming, so wait for the full answer |
| `reply = response['message']['content']` | take out the text |
| `display(Markdown(reply))` | show it formatted |

## The two calls compared

| | OpenAI | Ollama |
|---|---|---|
| Where it runs | OpenAI's computers | your computer |
| Cost | paid | free |
| The call | `openai.chat.completions.create(...)` | `ollama.chat(...)` |
| The text (no streaming) | `response.choices[0].message.content` | `response['message']['content']` |

---

# Part 3: the week 1 exercise

This is a shorter version of Part 2: you ask a technical question and OpenAI's model answers.

## Before you run it

You need your OpenAI API key in `.env` (see Part 2). Ollama is not needed, because the Llama cell is
still empty.

## Step by step

### 1. Imports

```python
# imports

import os
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display, update_display
```

| Line | Meaning |
|---|---|
| `import os` | tools for talking to the operating system. This notebook does not use it, so it could be removed |
| `from dotenv import load_dotenv` | reads your `.env` file |
| `from openai import OpenAI` | the class used to talk to OpenAI |
| `from IPython.display import ...` | show formatted text, and update it on screen |

### 2. The model names

```python
# constants

MODEL_GPT = 'gpt-4o-mini'
MODEL_LLAMA = 'llama3.2'
```

The same two constants as Part 2. `MODEL_LLAMA` is defined but not yet used.

### 3. Set up

```python
# set up environment

load_dotenv(override=True)
openai = OpenAI()
```

| Line | Meaning |
|---|---|
| `load_dotenv(override=True)` | read `.env`. `override=True` means its values replace any already set on your computer |
| `openai = OpenAI()` | create the client |

### 4. The question

```python
# here is the question; type over this to ask something new

question = """
Please explain what this code does and why:
yield from {book.get("author") for book in books if book.get("author")}
"""
```

A string over several lines. Part 2 explains what the code inside the question does.

### 5. GPT answers, with streaming

```python
# Get gpt-4o-mini to answer, with streaming

stream = openai.chat.completions.create(
    model=MODEL_GPT,
    messages=[{"role": "user", "content": question}],
    stream=True,
)

response = ""
display_handle = display(Markdown(""), display_id=True)
for chunk in stream:
    response += chunk.choices[0].delta.content or ""
    update_display(Markdown(response), display_id=display_handle.display_id)
```

| Line | Meaning |
|---|---|
| `stream = openai.chat.completions.create(` | start the call. The brackets let it run over several lines |
| `model=MODEL_GPT,` | which model answers |
| `messages=[{"role": "user", "content": question}],` | a list with one message. There is no system prompt, so the model uses its usual behaviour |
| `stream=True,` | ask for the reply in pieces |
| `response = ""` | an empty string to collect the pieces |
| `display_handle = display(...)` | make an output area that can be updated |
| `for chunk in stream:` | repeat for each piece |
| `response += chunk.choices[0].delta.content or ""` | add the new text, or nothing if the piece has none |
| `update_display(...)` | redraw the answer so far |

Unlike Part 2, there is no `replace` line, so code blocks display correctly.

### 6. Llama (still to do)

```python
# Get Llama 3.2 to answer
```

This cell holds only a comment, so running it does nothing. To finish the exercise, add:

```python
import ollama

response = ollama.chat(model=MODEL_LLAMA, messages=[{"role": "user", "content": question}])
display(Markdown(response['message']['content']))
```

---

# Part 4: a maths tutor that reads a photo

The same pattern, put to a new use: you give it a photo of a maths problem. Two models solve it, one
paid (OpenAI) and one local (Gemma), and the answers are saved to files.

## Before you run it

- Your OpenAI API key is in `.env`.
- Ollama is running, with the model downloaded: `ollama pull gemma4:e2b-it-qat`.
- A photo named `sample-question_1.jpg` is in the `week1` folder.

## Step by step

### 1. Imports

```python
# imports

import os
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display, update_display
```

The same as Part 3.

### 2. The model names

```python
# constants

MODEL_GPT = 'gpt-4o-mini'
MODEL_GEMMA = 'gemma4:e2b-it-qat'   # vision model already installed in Ollama (see: ollama list)
```

| Line | Meaning |
|---|---|
| `MODEL_GPT = 'gpt-4o-mini'` | the OpenAI model |
| `MODEL_GEMMA = '...'` | a local model that can read images (a **vision** model) |

### 3. Set up

```python
# set up environment

load_dotenv(override=True)
openai = OpenAI()
```

The same as Part 3.

### 4. The instructions and the photo

```python
# here is the question: a photo of a maths problem

import base64
import mimetypes

system_prompt = """You are a friendly Grade 6 maths tutor.
Solve the problem step by step, explain each step in simple language,
and state the final answer clearly at the end.
Write all fractions and maths expressions in LaTeX, using $...$ for inline
maths and $$...$$ for maths on its own line (for example $\\frac{3}{4}$).
Do not use \\( \\) or \\[ \\] delimiters."""

image_path = "sample-question_1.jpg"   # photo in the week1 folder; change the name to use another

mime_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
with open(image_path, "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode("utf-8")

question = "Solve the maths question in this photo."
```

| Line | Meaning |
|---|---|
| `import base64` | a tool that turns a file's bytes into plain text |
| `import mimetypes` | a tool that works out a file's type from its name |
| `system_prompt = """..."""` | the model's job: a Grade 6 maths tutor |
| `Write all fractions ... in LaTeX` | **LaTeX** is a way of typing maths, so `$\frac{3}{4}$` displays as a fraction. In the code the backslash is doubled, so Python keeps one |
| `Do not use ... delimiters.` | asks for `$` marks only, which the display can show |
| `image_path = "sample-question_1.jpg"` | which photo to read |
| `mime_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"` | the file type, such as `image/jpeg`. The fallback is used if it cannot be guessed |
| `with open(image_path, "rb") as f:` | open the file for reading (`r`) as raw bytes (`b`). It closes itself afterwards |
| `image_b64 = base64.b64encode(f.read()).decode("utf-8")` | read the bytes, encode them as text (**base64**), and make that a normal string |
| `question = "..."` | the words sent with the photo |

A request is sent as text, which is why the photo has to be turned into text first.

### 5. GPT reads the photo

```python
# Get gpt-4o-mini to answer, with streaming

messages = [
    {"role": "system", "content": system_prompt},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": question},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
            },
        ],
    },
]

stream = openai.chat.completions.create(
    model=MODEL_GPT,
    messages=messages,
    stream=True,
)

response = ""
display_handle = display(Markdown(""), display_id=True)
for chunk in stream:
    response += chunk.choices[0].delta.content or ""
    update_display(Markdown(response), display_id=display_handle.display_id)
```

| Line | Meaning |
|---|---|
| `messages = [` | start the conversation list |
| `{"role": "system", "content": system_prompt},` | the tutor instructions |
| `"role": "user",` | the second message is your request |
| `"content": [` | a list, because there are two things to send |
| `{"type": "text", "text": question},` | the words |
| `"type": "image_url",` | the other item is a picture |
| `"image_url": {"url": f"data:{mime_type};base64,{image_b64}"},` | a **data URL**: the photo itself written into the address, so no website is needed |
| `stream = openai.chat.completions.create(...)` | send it, asking for pieces. This call costs money and sends the photo to OpenAI |
| `for chunk in stream:` and the lines inside | collect and show the answer, as in Part 3 |

### 6. Save the answer

```python
# Save the answer as a markdown file

from pathlib import Path

output_path = Path(image_path).with_suffix(".md")   # e.g. sample-question_1.md
output_path.write_text(response, encoding="utf-8")
print(f"Saved to {output_path}")
```

| Line | Meaning |
|---|---|
| `from pathlib import Path` | a tool for working with file names |
| `output_path = Path(image_path).with_suffix(".md")` | the photo's name, ending in `.md` instead of `.jpg` |
| `output_path.write_text(response, encoding="utf-8")` | write the answer to that file. An older file of that name is replaced |
| `print(f"Saved to {output_path}")` | tell you where it went |

### 7. Gemma reads the same photo

```python
# Get Gemma to answer, with streaming (runs locally via Ollama)

ollama = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

stream = ollama.chat.completions.create(
    model=MODEL_GEMMA,
    messages=messages,   # same messages (system prompt + photo) as the GPT call
    stream=True,
)

response_gemma = ""
display_handle = display(Markdown(""), display_id=True)
for chunk in stream:
    response_gemma += chunk.choices[0].delta.content or ""
    update_display(Markdown(response_gemma), display_id=display_handle.display_id)
```

| Line | Meaning |
|---|---|
| `ollama = OpenAI(base_url=..., api_key="ollama")` | a second client, pointed at your own computer. The library insists on a key, but Ollama ignores it |
| `stream = ollama.chat.completions.create(` | the same method as before |
| `model=MODEL_GEMMA,` | the local model |
| `messages=messages,` | the same instructions and photo, so the comparison is fair |
| `response_gemma = ""` | a separate string, so GPT's answer is kept |
| `for chunk in stream:` and the lines inside | collect and show the answer |

Here `ollama` is a variable holding an OpenAI client. It is not the `ollama` library used in Parts 1
and 2.

### 8. Make a web page of Gemma's answer

This is one long cell, shown here in three pieces. It mixes three languages: **Python** builds the
file, **HTML** describes the page, and **JavaScript** runs in the browser to format the answer.

**Start of the cell**

```python
import json
import webbrowser
from pathlib import Path
```

| Line | Meaning |
|---|---|
| `import json` | a tool that can write a Python string in a form JavaScript understands |
| `import webbrowser` | opens pages in your browser |
| `from pathlib import Path` | file names, as before |

**The page template**

```python
page = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Gemma answer</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; line-height: 1.6; }
</style>
</head>
<body>
<div id="content"></div>
<script>
  const md = __ANSWER__;
  // keep the maths safe from the markdown converter, then put it back
  const math = [];
  const safe = md.replace(/\\$\\$([\\s\\S]+?)\\$\\$|\\$([^$\\n]+?)\\$/g, (m) => {
    math.push(m.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"));
    return "@@MATH" + (math.length - 1) + "@@";
  });
  const html = marked.parse(safe).replace(/@@MATH(\\d+)@@/g, (m, i) => math[i]);
  const el = document.getElementById("content");
  el.innerHTML = html;
  renderMathInElement(el, { delimiters: [
    { left: "$$", right: "$$", display: true },
    { left: "$", right: "$", display: false }
  ]});
</script>
</body>
</html>
"""
```

| Line | Meaning |
|---|---|
| `page = """..."""` | the whole web page, stored as one string |
| `<!DOCTYPE html>`, `<html>`, `<head>`, `<body>` | the standard outline of a web page |
| `<meta charset="utf-8">` | use the text encoding that handles all characters |
| `<title>` | the name shown on the browser tab |
| `<link ...katex.min.css>` | styling for maths |
| `<script src=...marked.min.js>` | loads **marked**, which turns Markdown into HTML |
| `<script src=...katex.min.js>` and `auto-render` | load **KaTeX**, which draws the LaTeX maths |
| `<style> body { ... } </style>` | the font, width, margins and line spacing |
| `<div id="content"></div>` | an empty box where the answer will go |
| `const md = __ANSWER__;` | `__ANSWER__` is a placeholder that Python fills in later |
| `const math = [];` | an empty list to hold the maths while the Markdown is converted |
| `const safe = md.replace(/.../g, (m) => {` | find each piece of maths between `$` or `$$` marks. The pattern is a **regular expression** |
| `math.push(m.replace(...))` | store the maths, with `&`, `<` and `>` made safe for HTML |
| `return "@@MATH" + (math.length - 1) + "@@";` | leave a numbered marker in its place |
| `});` | end of that step |
| `const html = marked.parse(safe).replace(...)` | convert the Markdown to HTML, then put the maths back |
| `const el = document.getElementById("content");` | find the empty box |
| `el.innerHTML = html;` | put the answer in it |
| `renderMathInElement(el, { delimiters: [...] });` | draw the maths. `display: true` puts it on its own line |

**End of the cell**

```python
answer_js = json.dumps(response_gemma).replace("</", "<\\/")   # keeps the text safe inside <script>
html_path = Path(image_path).with_name(Path(image_path).stem + "_gemma.html")   # e.g. sample-question_1_gemma.html
html_path.write_text(page.replace("__ANSWER__", answer_js), encoding="utf-8")
print(f"Saved to {html_path}")

webbrowser.open(html_path.resolve().as_uri())   # opens it in your browser
```

| Line | Meaning |
|---|---|
| `answer_js = json.dumps(response_gemma).replace(...)` | prepare the answer to sit inside the script, so it cannot end the script early |
| `html_path = Path(image_path).with_name(...)` | the new file name, the photo's name plus `_gemma.html` |
| `html_path.write_text(page.replace("__ANSWER__", answer_js), ...)` | fill in the placeholder and save the page |
| `print(f"Saved to {html_path}")` | tell you where it went |
| `webbrowser.open(html_path.resolve().as_uri())` | open the saved file. `resolve()` gives the full path and `as_uri()` turns it into a `file://` address |

Two things to know:

- The page downloads marked and KaTeX when opened, so it needs an internet connection.
- The page shows the model's reply as HTML without cleaning it. That is fine for your own practice,
  but an app for other people should clean it first.

---

## Try it yourself

Change one thing at a time, then run the changed cell and the cells below it.

1. **Language:** in Part 1, change the last sentence of the system prompt to
   `Respond in markdown in Spanish.`
2. **Your own page:** run `display_summary(...)` with another address.
3. **See what is sent:** add `print(user_prompt_for(ed))` in a new cell.
4. **Your own question:** replace the text in `question`.
5. **Ask interactively:** replace the `question = """..."""` cell with
   `question = input("Please enter your question:")`.

## Words to remember

| Word | Meaning |
|---|---|
| API | a way for your program to ask another service to do something |
| API key | the password that identifies you to a paid service |
| client | the object that sends your requests |
| prompt | the text you send to a model |
| scraping | reading a web page with code |
| class | a template for making objects |
| object | one thing made from a class |
| function | reusable, named block of code |
| list `[ ]` | ordered items, picked by position |
| dictionary `{ }` | values picked by key |
| set | a collection with no duplicates |
| loop | code that repeats |
| streaming | receiving a reply piece by piece |
