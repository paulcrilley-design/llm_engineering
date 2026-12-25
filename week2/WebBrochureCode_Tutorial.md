# Tutorial: a company brochure and opportunity finder, step by step

This explains [WebScraperExample.py](WebScraperExample.py). You type a company name and a web
address into a web page, and it writes a brochure about the company. Then you can enter a potential client's web
address, and it suggests business opportunities: ways your company's services could help them.

| Piece | What it does |
|---|---|
| [scraper.py](scraper.py) | downloads a page and pulls out its text or its links |
| `openai/gpt-6-luna`, through OpenRouter | chooses which links matter, then writes the brochure or the list of opportunities |
| Gradio | the web page you type into |

It builds on the brochure notebook in [week 1, day 5](../week1/day5.ipynb) and the Gradio app at the
end of [day2.ipynb](day2.ipynb).

## The big idea

A model cannot browse the web by itself here. Your program fetches the pages and puts their text in
the **prompt**, the text you send to the model.

1. Read the links on the landing page.
2. Ask the model which links are worth reading. (**First call**)
3. Download those pages.
4. Send all the text to the model and ask for a brochure. (**Second call**)
5. Show the brochure as it is written.

Chaining calls like this, where one answer decides what goes into the next request, is a common
pattern.

The follow-up, finding opportunities, reuses the same steps. It reads **your** website and the
**client's** website, choosing links on each (two calls), then sends both sets of text to the model
to compare them (a third call).

## Before you run it

- You need an [OpenRouter](https://openrouter.ai) **API key**, the password that identifies you and
  is how you get billed. OpenRouter is one service that passes your requests on to models from many
  companies. Add credit to your account, then put the key in a file called `.env` as
  `OPENROUTER_API_KEY=your-key-here`. Never share or commit that file.
- In a terminal, from the `week2` folder, run:

```bash
uv run python WebScraperExample.py
```

The page opens in your browser. The terminal shows its address, usually
<http://127.0.0.1:7860>, with a higher number if that one is busy. `127.0.0.1` means "this
computer". Press `Ctrl+C` in the terminal to stop it.

A brochure makes two paid calls, and finding opportunities makes three. Opening the page costs
nothing. You do not need to create a brochure before looking for opportunities.

## Step by step

The file has `#` comments, notes for people that Python ignores. They are left out of the code
blocks here, because the tables explain each line.

### 1. Imports

```python
import json
import os
import sys
from urllib.parse import urljoin, urlparse

import gradio as gr
import requests
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from scraper import fetch_website_contents, fetch_website_links
```

An **import** loads code that someone else wrote, so you can use it.

| Line | Meaning |
|---|---|
| `import json` | turns JSON text into Python lists and dictionaries |
| `import os` | reads settings from the environment |
| `import sys` | lets the program stop with a message |
| `from urllib.parse import urljoin, urlparse` | tools that join and take apart web addresses |
| `import gradio as gr` | the library that builds the web page, nicknamed `gr` |
| `import requests` | downloads web pages. Here it is used to recognise download errors |
| `from dotenv import load_dotenv` | reads your `.env` file |
| `from openai import OpenAI, OpenAIError` | the class that talks to the model, and the error it raises. It is OpenAI's library, which also works with OpenRouter |
| `from scraper import ...` | two functions from `scraper.py` in the same folder |

### 2. Set up

```python
load_dotenv(override=True)

MODEL = "openai/gpt-6-luna"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    sys.exit("Add OPENROUTER_API_KEY to your .env file")
openrouter = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)
```

| Line | Meaning |
|---|---|
| `load_dotenv(override=True)` | read `.env`. Its values replace any already set on your computer |
| `MODEL = "openai/gpt-6-luna"` | which model answers. OpenRouter names start with the company. Capitals mean a setting that does not change |
| `OPENROUTER_BASE_URL = ...` | the address requests are sent to |
| `api_key = os.getenv(...)` | read your OpenRouter key from `.env` |
| `if not api_key:` and `sys.exit(...)` | stop if the key is missing. Without this, the library would send your OpenAI key, if you have one, to OpenRouter |
| `openrouter = OpenAI(base_url=..., api_key=...)` | create a **client**, your connection to OpenRouter |

### 3. What the scraper gives you

`scraper.py` is not changed by this program, but you need to know what it returns:

| Function | Returns |
|---|---|
| `fetch_website_contents(url)` | the page's title and visible text, cut to **2,000 characters** |
| `fetch_website_links(url)` | a list of the addresses the page links to |

**Scraping** means reading a web page with code.

### 4. The system prompts

A **system prompt** tells the model its job. There are three jobs (choosing links, writing a brochure, finding
opportunities), so there are three prompts.

```python
link_system_prompt = """
You are provided with a list of links found on a webpage.
You are able to decide which of the links are relevant to include in a brochure about the company,
such as links to an About page, or a Company page, products, services, customers, news, or Careers/Jobs pages.
Include every relevant link. Do not include Terms of Service, Privacy, login or email links.
You should respond in JSON as in this example:

{
    "links": [
        {"type": "about page", "url": "https://full.url/goes/here/about"},
        {"type": "careers page", "url": "https://another.full.url/careers"}
    ]
}
"""
```

The `""" ... """` marks make one **string** (text) over several lines. The example at the end matters:
showing the model the exact shape you want is called **one-shot prompting**. **JSON** is a way of
writing data that programs can read reliably.

```python
brochure_system_prompt = """
You are an assistant that analyzes the contents of several relevant pages from a company website
and creates a short brochure about the company for prospective customers, investors and recruits.
Respond in markdown without code blocks.
Include details of company culture, customers and careers/jobs if you have the information.
"""
```

**Markdown** is simple formatting, such as `**bold**`. Change this prompt to change the tone of the
brochure.

```python
opportunity_system_prompt = """
You are a business development analyst. You are given website text from our company
and from a potential client. Identify business opportunities where our company's services
could help the client. For each opportunity give the client's need, the evidence for it from their website,
the service of ours that fits, and a suggested first step.
Only offer services that our website shows we provide. Label anything you infer as an assumption,
and do not invent facts, figures or contact names. If there is no good fit, say so.
Respond in markdown without code blocks.
"""
```

| Instruction | Why it is there |
|---|---|
| `For each opportunity give ...` | asks for the same four points every time, so answers are easy to compare |
| `the evidence for it from their website` | lets you check where each idea came from |
| `Only offer services that our website shows ...` | stops the model promising things you do not do |
| `Label anything you infer as an assumption` | separates what the site says from the model's guesses |
| `do not invent ...` and `say so` | models tend to fill gaps; this gives it permission not to |

These instructions make mistakes less likely but cannot rule them out.

### 5. Choosing the links

```python
def select_relevant_links(url):
    links = "\n".join(dict.fromkeys(fetch_website_links(url)))
    user_prompt = f"""
Here is the list of links on the website {url} -
Please decide which of these are relevant web links for a brochure about the company,
respond with the full https URL in JSON format.

Links (some might be relative links):

{links}
"""
    response = openrouter.chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": link_system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)["links"]
```

A **function** is a named block of code that runs only when you call it.

| Line | Meaning |
|---|---|
| `def select_relevant_links(url):` | define a function that takes a web address |
| `fetch_website_links(url)` | get every link on the page |
| `dict.fromkeys(...)` | remove repeated links and keep their order |
| `"\n".join(...)` | make one piece of text, one link per line |
| `user_prompt = f"""..."""` | an **f-string**: `{url}` and `{links}` are replaced by their values |
| `openrouter.chat.completions.create(` | send the messages and wait for a reply. This costs money |
| `reasoning_effort="none",` | answer without extra thinking |
| `messages=[...]` | a **list** of two **dictionaries**: the job (`system`) and the request (`user`) |
| `response_format={"type": "json_object"},` | the reply must be valid JSON |
| `json.loads(...)["links"]` | turn the reply text into Python data and return the list under `links` |

A **relative link** such as `/about` leaves out the website name. The next function fills it in.

Follow the path of `response.choices[0].message.content`:

| Part | Meaning |
|---|---|
| `response` | everything OpenRouter sent back |
| `.choices` | a list of possible answers |
| `[0]` | the first one (Python counts from 0) |
| `.message.content` | its text |

### 6. Reading the chosen pages

```python
def fetch_page_and_all_relevant_links(url):
    result = f"## Landing Page:\n\n{fetch_website_contents(url)}\n## Relevant Links:\n"
    seen = {url.rstrip("/")}
    for link in select_relevant_links(url):
        full = urljoin(url, link["url"]).split("#")[0]
        if urlparse(full).scheme not in ("http", "https") or full.rstrip("/") in seen:
            continue
        seen.add(full.rstrip("/"))
        try:
            contents = fetch_website_contents(full)
        except (requests.RequestException, TypeError):
            continue
        result += f"\n\n### Link: {link['type']}\n{contents}"
    return result
```

| Line | Meaning |
|---|---|
| `result = f"## Landing Page: ..."` | start the collected text with the landing page. `\n` is a new line |
| `seen = {url.rstrip("/")}` | a **set** of addresses already read. `rstrip("/")` drops a final slash |
| `for link in select_relevant_links(url):` | a **loop** over the chosen links. This runs step 5 |
| `urljoin(url, link["url"])` | turn `/about` into a full address |
| `.split("#")[0]` | cut off `#section`, which points inside a page |
| `if urlparse(full).scheme not in ... or ... in seen:` | is it not a web page, or already read? |
| `continue` | skip to the next link |
| `seen.add(...)` | remember the address |
| `try:` and `except (...):` | if the page cannot be read, skip it instead of stopping |
| `result += ...` | add a heading and the page text. `+=` means "add to the end" |
| `return result` | hand back all the text |

The program follows links from the landing page only. It does not follow links found on those pages.

### 7. Two shared helpers

Both features need a tidy web address and a streamed reply, so each job has its own function and
is written only once.

**Tidying the address**

```python
def clean_url(url):
    url = url.strip()
    if not url:
        raise gr.Error("Please enter the landing page URL")
    if "://" not in url:
        url = "https://" + url
    return url
```

| Line | Meaning |
|---|---|
| `url = url.strip()` | remove spaces at the start and end |
| `if not url:` | if the box was left empty |
| `raise gr.Error(...)` | show an error message on the web page and stop |
| `if "://" not in url:` | add `https://` if you left it off |
| `return url` | hand back the tidied address |

**Calling the model and streaming the reply**

```python
def stream_reply(system_prompt, user_prompt):
    stream = openrouter.chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=True,
    )
    result = ""
    for chunk in stream:
        result += chunk.choices[0].delta.content or ""
        yield result
```

**Streaming** means the reply arrives in small pieces while it is being written.

| Line | Meaning |
|---|---|
| `def stream_reply(system_prompt, user_prompt):` | the two prompts are inputs, so any job can use this function |
| `stream=True,` | ask for the reply in pieces |
| `result = ""` | an empty string to collect the pieces |
| `for chunk in stream:` | repeat for each piece as it arrives |
| `chunk.choices[0].delta.content or ""` | the new text, or nothing if the piece has none |
| `yield result` | show everything written so far |

A function that uses `yield` is a **generator**. `return` hands back one value and ends the function;
`yield` hands back a value and carries on. Gradio shows each yielded value in place of the last, so
you send the whole text so far, not only the new piece.

### 8. Writing the brochure

```python
def stream_brochure(company_name, url):
    url = clean_url(url)

    yield "Reading the website..."
    try:
        user_prompt = f"""
You are looking at a company called: {company_name}
Here are the contents of its landing page and other relevant pages;
use this information to build a short brochure of the company in markdown without code blocks.

{fetch_page_and_all_relevant_links(url)}
"""
        yield from stream_reply(brochure_system_prompt, user_prompt)
    except requests.RequestException as e:
        raise gr.Error(f"Could not fetch {url}: {e}")
    except OpenAIError as e:
        raise gr.Error(f"OpenRouter returned an error: {e}")
```

| Line | Meaning |
|---|---|
| `url = clean_url(url)` | step 7's first helper |
| `yield "Reading the website..."` | show a progress message, then carry on |
| `try:` | watch for errors. The matching `except` lines come last |
| `{fetch_page_and_all_relevant_links(url)}` | run steps 5 and 6 and drop the text into the prompt |
| `yield from stream_reply(...)` | pass on every value the second helper yields |
| `except requests.RequestException as e:` | the landing page could not be downloaded |
| `except OpenAIError as e:` | OpenRouter could not be reached or refused the request |

### 9. Finding business opportunities

```python
def stream_opportunities(company_name, url, client_url):
    url = clean_url(url)
    client_url = clean_url(client_url)

    yield "Reading both websites..."
    try:
        user_prompt = f"""
Our company is called: {company_name}

# Our company's website

{fetch_page_and_all_relevant_links(url)}

# The potential client's website

{fetch_page_and_all_relevant_links(client_url)}
"""
        yield from stream_reply(opportunity_system_prompt, user_prompt)
    except requests.RequestException as e:
        raise gr.Error(f"Could not fetch a website: {e}")
    except OpenAIError as e:
        raise gr.Error(f"OpenRouter returned an error: {e}")
```

It has the same shape as the brochure function.

| Line | Meaning |
|---|---|
| `client_url` | the potential client's address, from the third box |
| `# Our company's website` | inside a string, `#` is not a comment. It is a Markdown heading the model reads |
| the two `{fetch_page_and_all_relevant_links(...)}` | read your website, then the client's. The headings tell the model which is which |
| `stream_reply(opportunity_system_prompt, ...)` | the same helper with a different system prompt, so a different job |

### 10. The web page

```python
with gr.Blocks(title="Brochure Generator") as view:
    gr.Markdown("# Brochure Generator")
    name_box = gr.Textbox(label="Our company name:")
    url_box = gr.Textbox(label="Our landing page URL including http:// or https://")
    gr.Examples(
        examples=[
            ["openUI", "https://openui.social"],
            ["Edward Donner", "https://edwarddonner.com"],
        ],
        inputs=[name_box, url_box],
        cache_examples=False,
    )
    brochure_button = gr.Button("Create brochure", variant="primary")
    brochure_output = gr.Markdown()

    gr.Markdown("## Business opportunities with a potential client")
    client_box = gr.Textbox(label="Potential client's landing page URL")
    client_button = gr.Button("Find opportunities", variant="primary")
    client_output = gr.Markdown()

    brochure_button.click(stream_brochure, [name_box, url_box], brochure_output)
    client_button.click(
        stream_opportunities, [name_box, url_box, client_box], client_output
    )
```

The day 2 notebook uses `gr.Interface`, which makes a page for **one** function. This page has two
features that share the company boxes, so it uses `gr.Blocks`, where you place each item yourself.
You still write no HTML.

| Line | Meaning |
|---|---|
| `with gr.Blocks(...) as view:` | everything indented below goes on the page, from top to bottom |
| `gr.Markdown("# ...")` | a heading |
| `name_box = gr.Textbox(...)` | a box to type in, kept in a variable so a button can read it |
| `gr.Examples(...)` | ready-made inputs. Clicking one fills the two company boxes |
| `cache_examples=False,` | do not run the examples in advance, which would cost money |
| `gr.Button(..., variant="primary")` | a button, highlighted |
| `brochure_output = gr.Markdown()` | an empty area where the result appears |
| `.click(function, inputs, output)` | when clicked, run the function with the boxes' contents and show what it yields |

The order of the boxes in the list must match the order of the function's inputs.

### 11. Starting it

```python
if __name__ == "__main__":
    view.launch(inbrowser=True)
```

| Line | Meaning |
|---|---|
| `if __name__ == "__main__":` | true only when you run this file, not when another file imports it |
| `view.launch(inbrowser=True)` | start the web server on your computer and open the page |

## How this differs from the notebooks

| | Notebooks | This file |
|---|---|---|
| Where it runs | cells in Jupyter | one program in a terminal |
| Page text | week 1 cuts the total to 5,000 characters; day 2 reads the landing page only | every chosen page, 2,000 characters each |
| Models | day 2 offers GPT or Claude | GPT only |
| Service | OpenAI and Anthropic directly | OpenRouter |

## Small flaws to know about

- A page that answers with an error such as **404** ("not found") or **403** ("forbidden") is read as
  if it were a normal page. To fix it, add `response.raise_for_status()` in `scraper.py` after each
  `requests.get`. This program already handles the error that line raises.
- `scraper.py` sets no time limit, so a website that never answers leaves you waiting. Adding
  `timeout=30` to each `requests.get` fixes it.
- Pages built by **JavaScript** in the browser may come back nearly empty. A tool such as Selenium,
  which drives a real browser, gets around this.
- Website text goes straight into the prompt, so a page could contain words that try to steer the
  model. Read a brochure before you use it.
- Links are chosen with the brochure's instructions, for the client's website too. Pages useful for
  finding opportunities, such as project or tender notices, could be missed.
- Opportunities are ideas drawn from a few web pages. Check them before you contact a client.

## Try it yourself

Change one thing at a time, then stop the program with `Ctrl+C` and run it again.

1. **Tone:** add `Be witty and entertaining.` to `brochure_system_prompt`.
2. **Language:** add `Respond in Spanish.` to the same prompt.
3. **See the chosen links:** add `print(link)` as the first line inside the `for` loop.
4. **See what is sent:** add `print(user_prompt)` just above `yield from stream_reply(...)`.
5. **Your own example:** add another `["Name", "https://..."]` line to `examples`.
6. **Ranking:** add `Rank the opportunities, strongest first.` to `opportunity_system_prompt`.

## Words to remember

| Word | Meaning |
|---|---|
| API | a way for your program to ask another service to do something |
| client | the object that sends your requests |
| prompt | the text you send to a model |
| scraping | reading a web page with code |
| JSON | a text format for data |
| function | reusable, named block of code |
| list `[ ]` | ordered items, picked by position |
| dictionary `{ }` | values picked by key |
| set | a collection with no duplicates |
| loop | code that repeats |
| streaming | receiving a reply piece by piece |
| generator | a function that yields values one at a time |
