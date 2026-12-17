# Problem 2: Wayfarer, AI Trip Planner

This problem lives in its own repository:
**[github.com/narasimhareddyvalam/Wayfarer](https://github.com/narasimhareddyvalam/Wayfarer)**

Wayfarer is a Flask web app that plans trips with a large language model. Users sign up and
describe a trip: destination, days, budget, month, mood, group, pace, type of stay and
activities. The app returns an hour-by-hour plan for every day, with costs and map links, built
around the real weather forecast. Users can edit any time slot, switch to a rainy-day plan,
rewrite one day with a short instruction, and keep every trip under **My trips**.

Built with Flask, SQLite, Open-Meteo and an OpenAI-compatible LLM API (Groq, or Gemini by
changing two settings).
