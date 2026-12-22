"""
Website summarizer using Ollama instead of OpenAI.
Summarizes the page you give it, and the pages it links to on the same website.

Usage: uv run solution01.py [url]
"""

# HOW TO READ THIS FILE
# - Lines starting with # are comments: notes for people, which Python ignores.
# - Text between """ and """ is a "string" (a piece of text) that can span several lines.
# - Indented lines belong to the line above them that ends with a colon (:).
# - The program does three things: download a web page, send its text to an AI
#   model running on your own computer, and print the summary the model writes.
#   It repeats this for each page.

# "import" loads code that someone else has already written, so we can use it here.

# sys is built into Python. We use it to read what you typed after the file name, and to quit.
import sys
# urllib.parse is built into Python; it takes web addresses apart and joins them.
from urllib.parse import urljoin, urlparse

# requests downloads things from the web. We need it here to recognise download errors.
import requests
# From the openai package we take OpenAI (the tool that talks to a model)
# and two kinds of error it can report. Ollama understands the same "language"
# as OpenAI, which is why this package works with it.
from openai import APIConnectionError, APIStatusError, OpenAI
# scraper is the file scraper.py in this folder. One function fetches a page's text,
# the other fetches the links on a page.
from scraper import fetch_website_contents, fetch_website_links

# Names in CAPITALS are settings that do not change while the program runs.

# The address where Ollama listens. "localhost" means "this computer";
# 11434 is the "port", like a door number.
OLLAMA_BASE_URL = "http://localhost:11434/v1"
# Which AI model to use. It must already be downloaded (ollama pull llama3.2).
MODEL = "llama3.2"

# The "system prompt": instructions telling the model how to behave.
# (A comment can't go inside the quotes, or it would be sent to the model too.)
system_prompt = """
You are a snarky assistant that analyzes the contents of a website,
and provides a short, snarky, humorous summary, ignoring text that might be navigation related.
Respond in markdown. Do not wrap the markdown in a code block - respond just with the markdown.
"""

# The start of the "user prompt": our actual request. The page text gets added to the end of it.
user_prompt_prefix = """
Here are the contents of a website.
Provide a short summary of this website.
If it includes news or announcements, then summarize these too.

"""


# "def" creates a function: a named set of steps we can run whenever we like.
# "website" in the brackets is the input: the text of the web page.
def messages_for(website):
    """Create message list for the LLM."""
    # "return" hands a result back to whoever called the function.
    # The square brackets [ ] make a list. Each { } is a "dictionary":
    # pairs of a label and a value.
    return [
        # First message: how the model should behave.
        {"role": "system", "content": system_prompt},
        # Second message: our request, with the page text joined on using +.
        {"role": "user", "content": user_prompt_prefix + website}
    # This bracket closes the list.
    ]


# This function takes a web address (url) and gives back a summary.
def summarize(url):
    """Fetch and summarize a website using Ollama."""
    # Set up the connection to Ollama. It needs no real password, but the
    # package insists on having one, so we give it the dummy word 'ollama'.
    ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key='ollama')
    # Download the page and keep its text in a "variable" (a named box) called website.
    website = fetch_website_contents(url)
    # Ask the model to reply to our messages. This is the slow step.
    response = ollama.chat.completions.create(
        # Which model should answer.
        model=MODEL,
        # What we are saying to it, built by the function above.
        messages=messages_for(website)
    # This bracket ends the request.
    )
    # The reply holds lots of details. We pick out just the text of the first answer.
    # (Python counts from 0, so [0] means "the first one".)
    return response.choices[0].message.content


# This function works out which pages to summarize.
def find_pages(url):
    """Return the start page plus the pages it links to on the same website."""
    # The website's name, without "www.", for example openui.social
    site = urlparse(url).netloc.removeprefix("www.")
    # A dictionary of pages found so far, used to avoid repeats.
    pages = {}
    # "for" repeats the indented lines once for each link, starting with your own address.
    for link in [url] + fetch_website_links(url):
        # Turn a short link like /about/ into a full address, and drop any #section.
        full = urljoin(url, link).split("#")[0]
        # Split the address into its parts (website name, path and so on).
        parts = urlparse(full)
        # Skip links that lead to other websites.
        if parts.netloc.removeprefix("www.") == site:
            # The "path" is the part after the website name, such as /about.
            # setdefault keeps only the first address seen for each path.
            pages.setdefault(parts.path.rstrip("/"), full)
    # Give back just the addresses, as a list.
    return list(pages.values())


# The main function runs the program from start to finish.
def main():
    """Summarize the URL given on the command line, or ask for one."""
    # sys.argv is the list of words you typed: [0] is the file name, [1] is the next word.
    # If there is a next word, use it as the address; otherwise ask you to type one.
    url = sys.argv[1] if len(sys.argv) > 1 else input("Enter a URL to summarize: ")
    # Remove any accidental spaces from the start and end.
    url = url.strip()
    # A full web address contains "://". If yours does not...
    if "://" not in url:
        # ...add "https://" to the front.
        url = "https://" + url

    # Show a progress message. "\n" means "start a new line".
    print("\nFetching and summarizing...\n")
    # "try" means: attempt this, and if something goes wrong, jump to a matching "except".
    try:
        # Go through the pages one at a time.
        for page in find_pages(url):
            # Show which page this is, as a heading.
            print(f"\n## {page}\n")
            # Get the summary and show it on screen.
            print(summarize(page))
    # The web page could not be downloaded. "e" holds the details of the problem.
    except requests.RequestException as e:
        # Quit and show a message. The f before the quotes lets {url} and {e}
        # be replaced by their actual values.
        sys.exit(f"Could not fetch a page from {url}: {e}")
    # Ollama did not answer at all, usually because it is not running.
    except APIConnectionError:
        sys.exit("Could not reach Ollama - start it with: ollama serve")
    # Ollama answered, but with an error, for example the model is not downloaded.
    except APIStatusError as e:
        sys.exit(f"Ollama returned an error: {e.message} (try: ollama pull {MODEL})")


# Python sets __name__ to "__main__" when you run this file directly.
# It does not when another file imports it, so main() won't start by surprise.
if __name__ == "__main__":
    # Start the program.
    main()
