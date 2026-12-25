# Tutorial: week 1 solutions, line by line

This explains every line of code in two notebooks:

| Part | Notebook | What it builds | Models used |
|---|---|---|---|
| 1 | [day2 SOLUTION.ipynb](solutions/day2%20SOLUTION.ipynb) | a web page summarizer | `llama3.2`, on your computer |
| 2 | [week1 SOLUTION.ipynb](solutions/week1%20SOLUTION.ipynb) | a technical question answerer | `gpt-4o-mini` (OpenAI) and `llama3.2` |

## The big idea

Both notebooks do the same three things:

1. Build some text to send (the **prompt**).
2. Send it to a model.
3. Show the reply.

Only the details change: where the text comes from, which model answers, and how the reply appears.

A notebook is made of **cells**. Run them from the top down, because later cells use things that
earlier cells create. A line starting with `#` is a **comment**: a note for people, which Python
ignores.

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
