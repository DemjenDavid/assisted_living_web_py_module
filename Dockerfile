FROM python:3.8-alpine
WORKDIR /assisted-living-flask-server
ADD . /assisted-living-flask-server
RUN apk update
RUN apk add make automake gcc g++ subversion python3-dev
RUN apk add --update --no-cache py3-numpy
RUN pip install -r requirements.txt
ENTRYPOINT ["./gunicorn.sh"]