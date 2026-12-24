# Tutorial: a three-way conversation between AI models

This explains the last code cell of `day1.ipynb`, in which three models talk to each other:

| Name | Model | Company | Personality |
|---|---|---|---|
| Alex | `gpt-6-luna` | OpenAI | argumentative and snarky |
| Blake | `claude-haiku-4-5` | Anthropic | polite peacemaker |
| Charlie | `gemini-3.1-flash-lite` | Google | curious and practical |

## The big idea

A model **remembers nothing** between calls. Each request starts from zero. To make a "conversation",
your program keeps the history itself and sends **all of it** every time.

So the whole cell is one loop:

1. Pick the next speaker.
2. Send that speaker the conversation so far.
3. Get a reply.
4. Add the reply to the conversation.
5. Repeat.

## The complete code

```python
# 3-way conversation: GPT (Alex), Claude (Blake) and Gemini (Charlie)
# This cell runs on its own, even after a Restart

# Imports repeated here so no earlier cell needs to have run
import os
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display

# Read the API keys from the .env file; override=True replaces any old values already loaded
load_dotenv(override=True)

# One client per provider. All use the OpenAI library: Anthropic and Google offer
# OpenAI-compatible endpoints, so only the key and base_url change
gpt_client = OpenAI()
claude_client = OpenAI(api_key=os.getenv("ANTHROPIC_API_KEY"), base_url="https://api.anthropic.com/v1/")
gemini_client = OpenAI(api_key=os.getenv("GOOGLE_API_KEY"), base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

# name: (client, model, personality)
# Dictionary { }: each key is a name, each value is a tuple ( ), not a list
speakers = {
    "Alex": (gpt_client, "gpt-6-luna", "very argumentative; you challenge everything, in a snarky way"),
    "Blake": (claude_client, "claude-haiku-4-5", "very polite; you look for common ground and calm things down"),
    "Charlie": (gemini_client, "gemini-3.1-flash-lite", "curious and practical; you ask questions and bring in real examples"),
}

# The shared history: one "Name: message" string per turn, seeded with greetings
# List [ ] of strings
conversation = ["Alex: Hi there", "Blake: Hi", "Charlie: Hello both"]


# Get the next message from one speaker (one API call)
def speak(name):
    # Look up this speaker's settings, and name the other two
    # speakers is a dictionary: [name] looks up the value for that key
    client, model, personality = speakers[name]
    others = " and ".join(other for other in speakers if other != name)

    # System prompt: who the model is and how it should reply
    system_prompt = f"""You are {name}, a chatbot who is {personality}.
You are in a conversation with {others}.
Reply with only your own words, in no more than 3 sentences, without your name in front."""

    # User prompt: the whole conversation so far. Models keep no memory between calls,
    # and with 3 speakers it is simpler to send one transcript than user/assistant turns
    history = "\n".join(conversation)
    user_prompt = f"""The conversation so far is as follows:
{history}
Now respond with what you would like to say next, as {name}."""

    # timeout=30 stops a stalled request from hanging the cell (seconds)
    response = client.chat.completions.create(
        model=model,
        # A list holding two dictionaries
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        timeout=30,
    )
    # choices is a list: [0] takes the first item
    return response.choices[0].message.content


# Show the opening greetings
for line in conversation:
    display(Markdown(line))

# Each speaker replies in turn, and each reply is added to the history
# so that the next speaker can see it
for round_number in range(3):  # 3 rounds = 9 API calls
    for name in speakers:
        reply = speak(name)
        # Adds a string to the list
        conversation.append(f"{name}: {reply}")
        display(Markdown(f"**{name}:** {reply}"))
```

## Step by step

### 1. Imports

```python
import os
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display
```

An **import** brings in code someone else wrote.

| Import | What it does |
|---|---|
| `os` | reads environment variables (settings held outside your code) |
| `load_dotenv` | loads the settings in your `.env` file |
| `OpenAI` | the object that sends requests to a model |
| `Markdown`, `display` | show nicely formatted text under the cell |

### 2. API keys

```python
load_dotenv(override=True)
```

An **API key** is a password that identifies you to a provider, and is how you get billed.
Keys live in `.env` so they never appear in your code or in git. `override=True` means
"if a value is already loaded, replace it with the one in the file".

### 3. Three clients

```python
gpt_client = OpenAI()
claude_client = OpenAI(api_key=os.getenv("ANTHROPIC_API_KEY"), base_url="https://api.anthropic.com/v1/")
```

A **client** is your connection to one provider. All three use the `OpenAI` class because Anthropic
and Google accept requests in the same shape as OpenAI's. Only two things change:

- `base_url`: the web address the request goes to.
- `api_key`: which password to send.

`OpenAI()` with nothing in the brackets uses OpenAI's address and reads `OPENAI_API_KEY` by itself.

### 4. The `speakers` dictionary

```python
speakers = {
    "Alex": (gpt_client, "gpt-6-luna", "very argumentative; ..."),
    ...
}
```

A **dictionary** stores pairs of `key: value`. You look a value up by its key:

```python
speakers["Alex"]   # gives Alex's (client, model, personality)
```

Each value is a **tuple**: a fixed group of items in round brackets. Keeping all settings here means
one function can serve all three speakers. To change a personality or model, edit one line.

### 5. The `conversation` list

```python
conversation = ["Alex: Hi there", "Blake: Hi", "Charlie: Hello both"]
```

A **list** is an ordered collection. This one is the shared memory. Each item is a **string** (text)
that starts with the speaker's name, so a model can tell who said what. The three greetings are
written by you, not by the models, and give them something to reply to.

### 6. The `speak` function

A **function** is a named block of code you can run repeatedly. `def speak(name):` defines it, and
`speak("Blake")` runs it with `name` set to `"Blake"`. Defining it does not run it.

#### 6a. Unpacking

```python
client, model, personality = speakers[name]
```

This looks up the tuple and splits it into three variables, in order.

#### 6b. Naming the others

```python
others = " and ".join(other for other in speakers if other != name)
```

Read it from the middle outwards:

- `for other in speakers` goes through the keys: Alex, Blake, Charlie.
- `if other != name` skips the current speaker (`!=` means "not equal").
- `" and ".join(...)` glues what is left together with " and ".

For Blake the result is `"Alex and Charlie"`.

#### 6c. The system prompt

```python
system_prompt = f"""You are {name}, a chatbot who is {personality}.
..."""
```

- The `f` makes it an **f-string**: anything in `{ }` is replaced by the variable's value.
- Triple quotes `"""` let the text run over several lines.

The **system prompt** sets the model's role and rules. The rule "without your name in front" is there
because the code adds the name itself; otherwise you might see "Blake: Blake: ...".

#### 6d. The user prompt

```python
history = "\n".join(conversation)
```

This turns the list into one block of text. `\n` means "new line":

```
Alex: Hi there
Blake: Hi
Charlie: Hello both
```

That block goes into the **user prompt**, followed by the request to speak next.

#### 6e. The API call

```python
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    timeout=30,
)
```

This is the only line that goes over the internet and costs money.

- `messages` is a list of two dictionaries.
- `role` says what kind of message it is; `content` is the text.
- `timeout=30` gives up on a request that gets no answer for 30 seconds. The library may retry
  before it reports an error.

#### 6f. Getting the reply out

```python
return response.choices[0].message.content
```

The response is a package with much more than text in it. Follow the path:

| Part | Meaning |
|---|---|
| `response` | everything the provider sent back |
| `.choices` | a list of possible answers (you asked for one) |
| `[0]` | the first one (Python counts from 0) |
| `.message` | the message in that answer |
| `.content` | its text |

`return` hands that text back to whoever called the function.

### 7. Running the conversation

```python
for line in conversation:
    display(Markdown(line))
```

A **for loop** repeats code once for each item. This one shows the three greetings.

```python
for round_number in range(3):
    for name in speakers:
        reply = speak(name)
        conversation.append(f"{name}: {reply}")
        display(Markdown(f"**{name}:** {reply}"))
```

This is a loop inside a loop:

- The **outer** loop runs 3 times (`range(3)` gives 0, 1, 2).
- The **inner** loop runs once per speaker.
- 3 × 3 = **9 API calls**.

`append` adds the reply to the end of the list, so the next speaker sees it. `**{name}:**` shows the
name in bold.

## How the history grows

| Call | Speaker | Lines of history sent |
|---|---|---|
| 1 | Alex | 3 (the greetings) |
| 2 | Blake | 4 |
| 3 | Charlie | 5 |
| ... | ... | ... |
| 9 | Charlie | 11 |

After the last reply, `conversation` holds 12 lines. Because every call resends everything, long
conversations cost more per turn.

## Try it yourself

Change one thing at a time, then run the cell again. Each full run makes 9 paid or quota-counted calls.

1. **Personalities:** make Alex an optimist and Blake a pessimist.
2. **Length:** change `range(3)` to `range(1)` for a cheap 3-call test.
3. **See what is sent:** add `print(user_prompt)` just above the API call.
4. **Order:** move Charlie to the top of `speakers` and see who speaks first.

## Words to remember

| Word | Meaning |
|---|---|
| API | a way for your program to ask another service to do something |
| client | the object that sends your requests |
| prompt | the text you send to a model |
| list `[ ]` | ordered items, picked by position |
| dictionary `{ }` | values picked by key |
| tuple `( )` | a fixed group of items |
| function | reusable, named block of code |
| loop | code that repeats |
