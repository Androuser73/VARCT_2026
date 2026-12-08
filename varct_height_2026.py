import krpc
import matplotlib.pyplot as plt
import time
def main():
    # Устанавливаем соединение с игрой
    connection = krpc.connect(name='altitude_monitor')
    ship = connection.space_center.active_vessel

    # Подготавливаем списки для записи параметров полёта
    flight_seconds = []
    height_data = []

    elapsed_time = 0

    print("Начато измерение высоты корабля...")

    # Отслеживаем высоту до достижения заданного значения
    while True:
        current_height = ship.flight().surface_altitude

        flight_seconds.append(elapsed_time)
        height_data.append(current_height)

        print(f"Прошло времени: {elapsed_time} с | Высота: {current_height:.2f} м")

        # Проверяем, достиг ли корабль высоты 90 км
        if current_height >= 90000:
            print("Высота 90 км достигнута. Измерения остановлены.")
            break

        time.sleep(1)
        elapsed_time += 1

    # Строим график изменения высоты
    plt.figure(figsize=(10, 6))
    plt.plot(flight_seconds, height_data, label='Высота корабля')

    plt.title('Изменение высоты во время полёта')
    plt.xlabel('Время полёта, с')
    plt.ylabel('Высота, м')

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()