def _construct_user_prompt(self, obs: EnvironmentObservation, memories: List[str], focus_type: str) -> str:
        """
        构建 User Message：描述当前的【博弈困境】,老版本
        """
        # 提取视野内的站点信息
        stations_desc = []
        for s in obs.nearby_stations:
            # 格式化站点信息，强调类型和价格
            s_type = "FAST Charger (Expensive)" if s.station_type == "FCS" else "SLOW Charger (Cheap)"
            desc = f"- ID: {s.station_id} | Type: {s_type} | Price: {s.price_per_kwh:.2f} $/kWh | Queue: {s.queue_length}"
            stations_desc.append(desc)
        
        station_text = "\n".join(stations_desc) if stations_desc else "No public stations nearby."

        # ★★★ 关键修改：构建决策困境 ★★★
        prompt = f"""
        [Current Situation]
        - Time: {obs.current_time.strftime('%H:%M')}
        - Location: {obs.location}
        - Battery (SoC): {obs.soc*100:.1f}% 
        - Traffic Status: {obs.traffic_status}

        [Surroundings & Options]
        {station_text}

        [Relevant Memories]
        {json.dumps(memories, ensure_ascii=False) if memories else "None."}

        [Decision Context]
        You are in a situation where you might need to choose between:
        1. **CHARGE NOW**: Go to a nearby station (listed above). 
           - If it's a FAST charger (FCS): It's quick but expensive. Good for reducing anxiety.
           - If it's a SLOW charger (SCS): It's cheap but takes time.
        2. **DRIVE / WAIT**: Ignore the stations and continue to your destination (e.g., Home/Work) or wait for better prices.
           - Risk: You might run out of battery if current SoC is too low.
           - Benefit: You save money and time if you can charge at your destination later.
        3. **Set Your Mental State (Crucial)**:
           - **DEEP_FOCUS**: Use when working, sleeping, or driving long distance with enough battery. 
             *Effect*: You will NOT be disturbed by minor price changes or battery drops. Only CRITICAL emergencies will wake you.
           - **LIGHT_SLEEP**: Use when waiting for lower prices or waiting for a charger. 
             *Effect*: You set a timer (`recheck_delay_min`). You wake up when timer ends OR if environment changes significantly.
           - **ALERT**: Use when battery is critical (<20%) or actively hunting for a spot.
             *Effect*: You check every minute.

        [Task]
        **Apply your Persona (Price Sensitivity & Range Anxiety) to make a choice.**
        - If you are **ANXIOUS**, you should prioritize charging even if it's expensive (FCS).
        - If you are **ECONOMICAL**, you should avoid FCS and wait for SCS, unless battery is critical (<20%).
        - If you are **WEALTHY/INSENSITIVE**, you prefer FCS for speed and convenience.

        Output strictly in JSON.
        IMPORTANT: Return result in JSON format strictly matching this structure:
        {{
            "thought_process": "Analyze your battery, price, and schedule constraints based on your personality.",
            "decision": "CHARGE" or "DRIVE" or "WAIT",
            "target_station_id": "Station_ID" or null,
            "reasoning_summary": "Short summary of why."
            "mental_state": "DEEP_FOCUS", "LIGHT_SLEEP", "ALERT"
            "recheck_delay_min": "If LIGHT_SLEEP, wake me up in X minutes. If DEEP_FOCUS, ignored. If ALERT, ignored (1 min)."
        }}
        """
        return prompt