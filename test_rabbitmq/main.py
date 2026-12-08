"""
Отпрвная точка файла, здесь запускается Producer (файл rabbitmq)
"""


from fastapi import FastAPI, Request
from pydantic import BaseModel
from rabbitmq import connect_rabbitmq, declare_orders_exchange, publish_json, declare_notifications_queue
from contextlib import asynccontextmanager
from config import *
import uuid


class Product(BaseModel):
    name: str
    price: int
    discount: int


class Order(BaseModel):
    user_id: int
    products: list[Product]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Подключаемся к rabbitMQ
    connection = await connect_rabbitmq()
    async with connection:
        # Создаем каналы
        channel = await connection.channel()
        
        # Создаем обменник
        orders_exchange = await declare_orders_exchange(channel)
        
        # Объявляем очередь
        await declare_notifications_queue(channel=channel, exchange=orders_exchange)
        
        # Сохраняем обменник, чтобы его можно бло использовать и вдругой части нашего кода
        app.state.orders_exchange = orders_exchange

        # обычно здесь пишут код для закрытия соединений или очистки ресурсов при остановке приложения.
        yield

app = FastAPI(lifespan=lifespan)

# Создаем ручку для создания запроса -> имитация работы передачи от одного сервиса сообщения другому.
@app.post("/orders")
async def create_order(payload: Order, request: Request):
    
    # Сохраняем в БД
    event_data = {
        "event_id": str(uuid.uuid4()),
        "user_id": payload.user_id,
        "event": "order.created",
        "producrs": [product.model_dump() for product in payload.products]
    }

    # Отправляем данные в обменник и он решает в какую очередь напаравить сообщение используя ключ маршрутизации
    await publish_json(
        exchange=request.app.state.orders_exchange,
        routing_key=ROUTING_KEY,
        data=event_data
    )

    return "success"
