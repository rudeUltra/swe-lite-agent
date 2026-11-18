slugify() keeps punctuation in the generated slug

I'm using `slugify` to build URLs from blog post titles and the output isn't URL-safe:

```python
>>> from textkit import slugify
>>> slugify("Hello, World!")
'hello,-world!'
>>> slugify("foo - bar")
'foo---bar'
```

I'd expect `'hello-world'` and `'foo-bar'`. A slug should only contain lowercase ASCII
letters and digits joined by the separator: any run of other characters should become a
single separator, and there should be no separator at the start or end of the slug.
