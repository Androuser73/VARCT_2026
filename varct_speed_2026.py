import krpc
import matplotlib.pyplot as plt
import time
def main():
    # Устанавливаем соединение с Kerbal Space Program
    connection = krpc.connect(name='flight_monitor')
    ship = connection.space_center.active_vessel

    # Списки для хранения результатов измерений
    flight_time = []
    velocity = []

    start_time = connection.space_center.ut

    print("Начато отслеживание параметров полёта...")

    # Считываем параметры корабля до достижения нужной высоты
    while True:
        current_time = connection.space_center.ut - start_time

        flight_info = ship.flight(ship.orbit.body.reference_frame)
        current_speed = flight_info.speed
        current_altitude = ship.flight().surface_altitude

        # Сохраняем полученные значения
        flight_time.append(current_time)
        velocity.append(current_speed)

        print(f"Время полёта: {current_time:.2f} с | Скорость: {current_speed:.2f} м/с")

        # Завершаем измерения на высоте 90 километров
        if current_altitude >= 90000:
            print("Необходимая высота достигнута. Сбор данных завершён.")
            break

        time.sleep(0.1)

    # Создаём график изменения скорости
    plt.figure(figsize=(10, 6))
    plt.plot(flight_time, velocity, label='Скорость корабля')

    plt.title('Изменение скорости корабля во время полёта')
    plt.xlabel('Время полёта, сек')
    plt.ylabel('Скорость, м/с')

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()