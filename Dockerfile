# The proxy alone. It passes calls on to the big model, logs them and shows which prompts repeat.
# It has no frugl. It trains and serves no small model. See "Run it in Docker" in README.md.
FROM python:3.13-slim

RUN useradd --create-home --uid 10001 promptjit \
 && mkdir -m 700 /home/promptjit/.promptjit \
 && chown promptjit:promptjit /home/promptjit/.promptjit
COPY promptjit /app/promptjit
WORKDIR /app
USER promptjit
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# The call log, the state of each group and the trained models. Keep it on a volume.
VOLUME /home/promptjit/.promptjit
EXPOSE 8400
# The config must keep the port 8400.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python3", "-c", "import http.client, sys; c = http.client.HTTPConnection('127.0.0.1', 8400, timeout=4); c.request('GET', '/healthz', headers={'Connection': 'close'}); r = c.getresponse(); r.read(); sys.exit(r.status != 200)"]
ENTRYPOINT ["python3", "-m", "promptjit"]
# It listens on all addresses of the container. So it does not start without team_keys in the config.
CMD ["/config/config.json", "--host", "0.0.0.0"]
